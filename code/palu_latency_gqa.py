"""Measure Palu's fused-kernel attention latency (TPOT) in a way that is COMPARABLE to our eff_v3 table.

Why this file exists
--------------------
Palu ships `run_latency_attention.py`, but it builds `LlamaConfig()` DEFAULTS: 32 attention heads and
32 KV heads (MHA, Llama-2 shape), and sets num_groups = num_attention_heads // group_size.
Llama-3.1-8B is GQA (8 KV heads). Using the shipped script would time Palu-on-GQA against an *MHA* baseline
whose cache is 4x larger, inflating Palu's speedup ~4x. That would be an unfair number.

This script therefore:
  (A) reproduces Palu's OWN setting (MHA, their args) as a control, so we know we drive their code correctly;
  (B) then builds the true Llama-3.1-8B shape (32 q-heads, 8 kv-heads, head_dim 128) with num_groups taken from
      the ACTUAL compressed checkpoint (num_key_value_heads // group_size = 2) and the checkpoint's real ranks,
      timing Palu attention against a GQA baseline of the same shape.

If the fused kernel does not support GQA, (B) will raise -- and we report that, rather than inventing a number.

Ranks are read from the compressed checkpoint's `head_wise_ranks` (mean over layers), so they describe the model
we actually evaluated in the accuracy tables.
"""
import argparse, json, statistics, traceback
import torch
from transformers.models.llama.modeling_llama import LlamaConfig, LlamaAttention, DynamicCache
from kernel.palu_attention import LlamaPaluAttention

DEV, DT = "cuda:0", torch.float16


def ckpt_ranks(path):
    c = json.load(open(f"{path}/config.json"))
    hwr, nl = c["head_wise_ranks"], c["num_hidden_layers"]
    k = [sum(v) for n, v in hwr.items() if n.endswith("k_proj")]
    v = [sum(v) for n, v in hwr.items() if n.endswith("v_proj")]
    ngroups = len(next(v for n, v in hwr.items() if n.endswith("k_proj")))
    return dict(rank_k=int(round(statistics.mean(k))), rank_v=int(round(statistics.mean(v))),
                n_groups=ngroups, n_layers=nl,
                rank_k_l0=k[0], rank_v_l0=v[0],
                nkv=c["num_key_value_heads"], nh=c["num_attention_heads"], hid=c["hidden_size"])


def timed_tpot(attn, cache_k_shape, cache_v_shape, prompt_len, repeats=50):
    cache = DynamicCache()
    cache.update(torch.randn(cache_k_shape, dtype=DT, device=DEV),
                 torch.randn(cache_v_shape, dtype=DT, device=DEV), 0)
    pos = torch.arange(prompt_len, prompt_len + 1, device=DEV)
    tok = torch.randn((1, 1, attn.config.hidden_size), dtype=DT, device=DEV)
    with torch.no_grad():
        for _ in range(15):                                            # warmup
            attn(tok, past_key_value=cache, position_ids=pos)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(repeats):
            attn(tok, past_key_value=cache, position_ids=pos)
        e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / repeats                                 # ms / output token


def base_cfg(nh, nkv, hid, maxpos=300000):
    c = LlamaConfig()
    c.num_attention_heads, c.num_key_value_heads, c.hidden_size = nh, nkv, hid
    c.max_position_embeddings = maxpos
    return c


def run_case(tag, nh, nkv, hid, group_size, rank_k, rank_v, n_groups, lengths):
    head_dim = hid // nh
    print(f"\n===== {tag} =====", flush=True)
    print(f"  q_heads={nh} kv_heads={nkv} head_dim={head_dim} | group_size={group_size} n_groups={n_groups} "
          f"| total_rank_k={rank_k} total_rank_v={rank_v}", flush=True)
    kv_full = 2 * nkv * head_dim
    kv_palu = rank_k + rank_v
    print(f"  KV per token: baseline {kv_full}  palu {kv_palu}  -> footprint {kv_palu/kv_full:.2%}", flush=True)

    # --- baseline attention of the SAME shape (this is the fairness fix) ---
    cfg = base_cfg(nh, nkv, hid)
    base = LlamaAttention(cfg, layer_idx=0).to(DEV, DT).eval()

    # --- palu attention ---
    pcfg = base_cfg(nh, nkv, hid)
    pcfg.group_size, pcfg.num_groups = group_size, n_groups
    pcfg.total_rank_k, pcfg.total_rank_v = rank_k, rank_v
    src = LlamaAttention(pcfg, layer_idx=0)
    palu = LlamaPaluAttention.from_attention(src, pcfg).to(DEV, DT).eval()

    for L in lengths:
        row = {"case": tag, "prompt_len": L, "footprint": round(kv_palu / kv_full, 4)}
        try:
            row["base_ms"] = round(timed_tpot(base, (1, nkv, L, head_dim), (1, nkv, L, head_dim), L), 4)
        except Exception as ex:
            row["base_ms"] = None; row["base_err"] = f"{type(ex).__name__}: {ex}"
        try:
            row["palu_ms"] = round(timed_tpot(palu, (1, n_groups, L, rank_k // n_groups),
                                              (1, n_groups, L, rank_v // n_groups), L), 4)
        except Exception as ex:
            row["palu_ms"] = None; row["palu_err"] = f"{type(ex).__name__}: {ex}"
        if row.get("base_ms") and row.get("palu_ms"):
            row["speedup"] = round(row["base_ms"] / row["palu_ms"], 3)
        print(f"  L={L:>6d}  base={row.get('base_ms')} ms  palu={row.get('palu_ms')} ms  "
              f"speedup={row.get('speedup')}  {row.get('palu_err','')}{row.get('base_err','')}", flush=True)
        yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="Llama-3.1-8B-Instruct_ratio-0.2_gs-4-fisher_uniform-whiten")
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--out", default="palu_latency_gqa.json")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    info = ckpt_ranks(a.ckpt)
    print(f"checkpoint {a.ckpt}\n  {info}", flush=True)

    rows = []
    # (A) CONTROL: Palu's own shipped setting (MHA, their README example ranks)
    try:
        rows += list(run_case("A_palu_own_MHA_setting(control)", nh=32, nkv=32, hid=4096,
                              group_size=4, rank_k=1024, rank_v=3072, n_groups=32 // 4, lengths=lengths))
    except Exception:
        print("  CONTROL FAILED:\n" + traceback.format_exc(), flush=True)

    # (B) the real thing: Llama-3.1-8B GQA shape, ranks from the compressed checkpoint we evaluated
    try:
        rows += list(run_case("B_llama31_GQA(real)", nh=info["nh"], nkv=info["nkv"], hid=info["hid"],
                              group_size=4, rank_k=info["rank_k"], rank_v=info["rank_v"],
                              n_groups=info["n_groups"], lengths=lengths))
    except Exception:
        print("  *** GQA CASE FAILED -- Palu's fused kernel likely does not support GQA:\n"
              + traceback.format_exc(), flush=True)

    json.dump({"ckpt_info": info, "rows": rows}, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}\nPALU_LATENCY_DONE", flush=True)
