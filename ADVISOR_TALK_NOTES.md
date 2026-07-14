# VarRate — advisor talk, speaker notes

**17 slides · 20-minute slot · ~17.5 min of speaking, the rest is that questions.**

Deck: `VarRate_Advisor_Update.pptx` (notes are also embedded in the PowerPoint notes pane).

---

## Slide 1 — Title  ·  *0:30*

**Say:** "This is where VarRate stands. Headline: we compress the KV cache 5x with no training,
and unlike the deletion methods, we never throw a token away."

Set the frame: "I'll spend most of the time on one idea and one result -- what happens when you
reuse a compressed document. About 15 minutes, then questions."

Don't linger.

## Slide 2 — The problem  ·  *0:45*

**Say:** The KV cache is the model's running memory of everything it has read. It grows with every
token; at long context it gets bigger than the model's own weights, and it is the thing that limits
how much context you can actually serve.

Goal: shrink it a lot, without the model getting worse.

Your advisor knows this. **Move fast -- 30-45 seconds.**

## Slide 3 — What's out there  ·  *0:50*

**Say:** Two families today.
- **Delete** the unimportant tokens (SnapKV, H2O, StreamingLLM).
- **Shrink everything equally** -- keep every token but compress each to the same smaller size (Palu).

Quantization is a third, orthogonal axis -- it composes with either.

**Why this framing matters:** the 2x2 on slide 6 depends on it. Plant it now.

## Slide 4 — The catch  ·  *1:15*

⭐ **This slide is the whole paper.** Everything after is the answer to the question at the bottom.

**Say:**
- Deleting is **irreversible**. It works great *if you know the question in advance* -- because the
  importance score is read off the last chunk of the prompt, which usually *contains* the question.
- But compress a document once and ask a *different* question later, and the score is stale -- and
  whatever it deleted is gone. Deletion methods lose **11-15 points** this way.
- Shrinking equally never deletes, but it spends the same budget on the boring parts as the critical ones.

**Land the question:** "What if we never fully delete anything -- but don't spend evenly either?"

Pause here. Let it sit.

## Slide 5 — Our idea, in one picture  ·  *1:15*

**Walk the four panels:** (a) deletion -- tokens gone for good. (b) uniform shrink -- everyone gets the
same small budget. (c) the uncompressed original. (d) **ours** -- every token keeps a minimum, and
important tokens get more.

**The one sentence to say out loud:** "Rank should be **allocated**, not **evicted**."

**Critical point:** (d) uses **the same budget** as (a) and (b). We are not buying extra memory -- we are
deciding where it goes.

## Slide 6 — Why it's novel  ·  *0:50*

**Say:** Two axes -- does the budget vary per token, and do you need training?
- Delete / shrink-equally: uniform budget, no training.
- **MatryoshkaKV** and similar: budget *does* vary per token -- but only by **training a custom model**.
- The training-free + variable-rate cell was **empty**. We fill it.

**If running late, cut this to 20 seconds:** "We're the first training-free method that varies the
budget per token." Move on.

## Slide 7 — How it works  ·  *1:00*

**Say:** Three steps.
1. Reuse an existing signal -- SnapKV's attention score -- for how much attention each token is getting.
2. Give each token a budget proportional to that score, with a floor so nobody hits zero.
3. Do the compression in a low-rank basis built offline from the model's own activations.

**Then set up the next two slides:** "Nothing here is trained. Let me unpack the two pieces -- where the
score comes from, and how it becomes a budget." 

## Slide 8 — Where the score comes from  ·  *1:15*

⭐ **The line to open with:** "We don't *learn* importance -- we **read it off** the frozen model."

**Mechanism (say it concretely):** Take the last 64 tokens of the prompt. Use *their* query vectors
against every earlier token's key -- softmax, then average over the 64. That gives one number per token:
how much attention did the model itself pay to it while reading the end of the prompt.

**Make it concrete:** if the prompt ends with "what was the Q3 revenue?", those 64 positions are looking
for revenue -- so the document tokens holding the revenue sentence light up.

**Cost:** ~0.1% of the cost of reading the document -- 64 queries, not the whole prompt against itself.

⭐ **THE HOOK -- say this deliberately:** "It works *because the question usually sits in those last 64
tokens.* Which is exactly the crack we drive into -- take the question away and the signal goes stale.
Hold that thought." (This sets up slide 13.)

## Slide 9 — Water-filling  ·  *1:20*

**Say:** The rule, in three steps -- point at the formula:
1. Every token starts at a **floor**. Nobody gets zero.
2. The rest of the budget is poured out **in proportion to importance**.
3. Nobody exceeds the **cap**. Raise the level until the budget is exactly spent.

⭐ **The point your advisor will care about most:** "**Lambda is not a tuned parameter.** It's *solved* --
there is exactly one value that makes the ranks sum to the budget, and it's recomputed for every layer of
every input. There is nothing to fit."

**Training-free, precisely:** no gradients, no labels, no fine-tuning. The *only* thing prepared in
advance is a PCA basis -- an SVD over six unlabeled documents.

**Close:** "Same memory as uniform. We just spend it differently." 

## Slide 10 — How we tested it  ·  *0:40*

**Say:** Two models (Llama-3.1-8B, Qwen2.5-7B) plus Mistral as a spot-check. LongBench, 16 tasks,
200 examples each, greedy decoding. 20% budget = 5x compression.

Every baseline runs from **one** KVPress install at a **measured** -- not nominal -- memory budget.

**Worth one line:** "We report paired bootstrap CIs and sign tests. None of the papers we compare against
run significance tests at all."

**Fast. 30-40 seconds.**

## Slide 11 — Results -- accuracy  ·  *1:30*

⚠️ **THE HONESTY SLIDE. Get ahead of it -- do not let him find it.**

**Say the good part:** Within 0.3 points of uncompressed on Llama (45.69 vs 46.01), within 0.8 on Qwen
(48.00 vs 48.79). Averaged over both models, VarRate is the **best matched-memory method** (46.85).

**Then volunteer the weakness before he asks:**
"On Llama we're nominally **4th of 7** -- PyramidKV 46.02, KIVI-4 45.94, SnapKV 45.79, us 45.69. But
paired over the 16 tasks, **all three of those gaps are statistical ties** -- the confidence intervals
straddle zero (-0.33, -0.26, -0.10)."

**Then the reversal:** "On Qwen the ordering flips and the gaps become **real**: we beat PyramidKV by
**+3.10** (p=0.001) and SnapKV by **+1.75** (p=0.022)."

**The claim to actually make:** "We are never *significantly worse* than any matched-memory baseline on
either model, and significantly better than several on Qwen. The defensible claim is **consistency**."

(KIVI-4 stores 31% of the cache -- 1.55x everyone else -- so it isn't a matched comparison anyway.)

## Slide 12 — Ablation -- allocation  ·  *1:00*

**Say:** This is the **cleanest measurement of what the idea buys.** "flat" is not a competing paper --
it is *VarRate with the allocation switched off*. Same code, same budget, same basis. Only the
allocation removed.

- Llama: **+2.22** (p=0.021, wins 13 of 16 tasks)
- Qwen: **+17.50** (p=0.001, 15 of 16)

**The colour:** Qwen only has 4 KV heads, which is brutal for uniform low-rank coding -- flat **collapses
to 30.50**, losing two-thirds of its multi-document QA score. Spending the same budget by salience
recovers almost all of it.

## Slide 13 — Ablation -- reusing a document  ·  *2:00*

⭐⭐ **THE HEADLINE RESULT. Slow down. This is why the paper exists.**

**FIRST -- mark the switch from every previous slide. Do NOT blur this:**
"Everything up to now was **query-aware**: the question is appended to the document *before* compression,
so the importance signal is **fresh**. That's the standard benchmark protocol, and every baseline gets it
too. **Now I change exactly one thing** -- I compress the document **once, before any question exists**,
which is the real reuse setting, so the same signal is now **stale**."

⚠️ **NEVER say 'we compress once AND append the question.'** They contradict each other: appending a
question means you compressed *for that question* -- per-query, not once. If he hears it, the reuse story
falls apart in that head. Query-aware = per-query = Table 1 (slide 11). Query-agnostic = compress-once-
and-reuse = this slide. Two different experiments.

**The control matters -- say it:** with the question withheld, the *uncompressed* model barely moves
(+0.08, +0.55). So whatever happens next is caused by **the compression**, not by the change of prompt.

**The collapse:**
- SnapKV **-12.96 / -14.66**, Ada-KV **-11.01 / -15.28**
- Expected Attention -- which was *built* to be query-agnostic -- collapses hardest of all: **-21.68**
  (its guess at the future query is itself learned from a prefill that normally holds the question).

**Us:** **-3.53 / -5.50.** Three to four times less.

**Why (the one sentence):** "Because rank is **allocated, not evicted**. A token the stale signal
misjudges gets **coarsened to a low rank** -- it is never deleted."

⚠️ **OWN THE KVZIP NUMBER BEFORE HE POINTS AT IT.** It's on the slide: on Qwen, KVzip scores 56.42 and we
score 51.79 -- **it beats us by 4.63.** Say plainly: "**We claim no accuracy advantage over KVzip
anywhere.** Our claim is cost -- that's the next slide." 

## Slide 14 — Cost  ·  *1:20*

**Say:** KVzip buys its robustness by **re-encoding the entire document through the model** to score it.
That costs **+372% prefill**. We cost **+44%**.

**The number to land:** "We come within **1.9 points** of its accuracy at roughly **one-eighth** the cost
to compress. And the genuinely cheap methods sit **ten-plus points below both** of us."

⚠️ **Volunteer the weakness -- he will ask anyway:**
"**There is no decode speedup yet.** 37.4 vs 37.5 tokens/sec -- unchanged. We reconstruct a full-length
cache, so the memory saving isn't realised at run time. That needs a **fused kernel**, and it's the top
item in next steps. It is our biggest gap."

**Then soften it honestly:** "The +44% is *unfused fp32 implementation*, not a floor -- the codec's actual
arithmetic is **2.61% of one forward pass**, and a bf16 variant cuts the overhead by 40%." 

## Slide 15 — Ablation -- which part works  ·  *1:00*

**Say:** Two ingredients, and both matter.

- **The signal matters:** swap attention for a *random* score and passage retrieval drops **99.5 -> 93.0**.
- **But the *graded* allocation matters too:** give the top tokens everything and everyone else the floor
  -- a hard cutoff -- and retrieval still hits 99.5, but summarization **falls to 29.0, below even flat's
  30.1**. Starving the unselected tokens destroys exactly the distributed context low-rank coding is good at.

**The conclusion:** the graded allocation -- not just the signal -- is what lets us hold coding's
summarization strength *while* gaining selection's retrieval strength.

⚠️ **If he asks "did you try a better signal?" -> see Q1 in the Q&A prep. This is the big one.**

## Slide 16 — Takeaway  ·  *0:50*

**Say:** One idea -- keep everything, but let importance decide how much detail each token keeps.
Decided automatically. No training.

**What it bought:**
- +2.22 to +17.50 over its own ablation
- 3-4x less degradation under document reuse
- KVzip-level robustness at ~1/8 the cost

**Next steps:** the fused kernel (the real gap), and closing the KVzip gap on Qwen.

**Timeline:** AAAI-27 -- abstract **July 21**, full paper **July 28**.

## Slide 17 — Questions  ·  *0:15*

Hand over. **Use the Q&A prep below -- especially Q1 (incremental) and Q3 (no speedup).**

---

# Q&A prep -- the questions he will actually ask

### Q1. "Isn't this incremental? You took SnapKV's score and textbook water-filling." ⭐ THE BIG ONE
**Answer with evidence, not defensiveness:**
- "We tested exactly that. An **oracle** that allocates rank by the gold answer span scores **100.0**;
  attention-mass scores **99.0**. **A perfect signal is worth one point.**"
- "And we swapped in a structurally different, principled second-order signal -- Fisher: attention squared,
  weighted by value distinctiveness through the output projection. It **ties on both models**."
- "So **the signal is not the lever. The allocation is.** That's the finding."
- **The kicker:** "Using the *same* signal as SnapKV is what makes the claim clean -- same signal, same
  budget, opposite failure mode. If we'd invented a fancier score, you couldn't tell whether the robustness
  came from the allocation or from the score. We'd have destroyed our own ablation."

### Q2. "Why are you only 4th on Llama?"
Nominally 4th; all three above us are **statistical ties** (paired over 16 tasks, CIs straddle zero:
-0.33, -0.26, -0.10). On Qwen the ordering reverses and the gaps become **significant** (+3.10, +1.75).
KIVI-4 stores 31% of the cache -- 1.55x everyone else -- so it isn't a matched comparison. The claim is
**consistency**: never significantly worse anywhere, significantly better than several on Qwen.

### Q3. "Where is the actual speedup?" ⚠️ OUR WEAKEST POINT
There isn't one yet. Decode is **unchanged** (37.4 vs 37.5 tok/s) because we reconstruct a full-length
cache. Realising the saving needs a **fused kernel** -- Palu wrote one but it's MHA-only and cannot run on
a GQA model. We measure accuracy at matched memory and compression cost separately, which is the standard
split in this literature. **Say it plainly; don't hedge.**

### Q4. "KVzip beats you. So why does your method matter?"
"It does -- on Qwen reuse, by 4.63 points. **We claim no accuracy advantage over KVzip anywhere.**
Our claim is **cost**: it re-encodes the whole document through the model (+372% prefill); we cost +44%.
We land within 1.9 points at **one-eighth** the price. The niche: **the cheapest way to get KVzip-level
reuse robustness, training-free.**"

### Q5. "Is lambda tuned?"
No. Lambda is **solved**, not chosen -- there is exactly one value that makes the ranks sum to the budget
(the sum is monotone in lambda), and it's recomputed per layer, per input. The only hyperparameters are
kappa=0.20, r_min=16, R=1024.

### Q6. "Why r_min = 16 and R = 1024?"
- **r_min:** ablated. We ran r_min = 0 -- it costs nothing, and the rank logs show **0.0% of tokens ever
  sit at the floor**. It's a worst-case guarantee, not a knob.
- **R = 1024:** honest answer -- it's the SVD truncation point, chosen to bound basis storage (~8.4 MB per
  layer), and comfortably above the mean allocated rank (~295). **We have not swept it. That ablation is
  running.** Don't bluff this one.

### Q7. "Is it really training-free?"
Yes -- no gradients, no labels, no fine-tuning, no architecture change. The only data-dependent artifact
is a PCA basis (an SVD over six unlabeled documents), and rebuilding it from different examples -- or
different *tasks* -- moves every result by at most 1.8 points, inside the CIs.

### Q8. "What about quantization?"
Orthogonal, and they **compose**. Quantizing our coefficients to 3 bits leaves accuracy essentially
unchanged (99.5 / 31.3 / 30.4 vs 99.5 / 32.0 / 30.4) at **9% of the cache**.

### Q9. "Does it hold on a third model?"
Mistral-7B: uniform rank collapses on retrieval (29.1 at a 15% budget) while VarRate holds **73.6**,
within two points of the uncompressed 75.6.

### Q10. "Wait -- don't you append the question to the document? Then how is it 'compressed once'?" ⭐
Two different experiments. **Main accuracy (Table 1) is query-aware:** the question is appended before
compression (`router_run.py:64`), so the signal is fresh -- the standard benchmark protocol, identical
for every baseline. **The reuse result (Sec 4.3) is query-agnostic** (`QUERY_AWARE=0`): the question is
withheld, the signal is stale -- the genuine compress-once-and-reuse setting. Appending a question =
compressing *for* that question = per-query; that is not "once." The reuse experiment is the one where we
don't, and it is the one that carries the paper. **Never conflate the two out loud.**

### Q11. "At serving time, when a new query arrives, what actually runs?"
You append the query to the **already-compressed document cache** and run a forward pass over **only the
query tokens** -- they attend back to the compressed document; the document is **not** re-read or
re-compressed. Then you decode the answer autoregressively from that same cache. That is the whole point
of reuse: prefilling a long document is the expensive part, and it is paid **once** and amortized across
many queries. (Contrast KVzip, which re-encodes the entire document through the model to compress it:
+372%.) Note it is the **cache** that is compressed, never the model -- the weights are frozen throughout.

---

# Timing

| # | slide | budget | cumulative |
|---|---|---|---|
| 1 | Title | 0:30 | 0:30 |
| 2 | The problem | 0:45 | 1:15 |
| 3 | What's out there | 0:50 | 2:05 |
| 4 | The catch | 1:15 | 3:20 |
| 5 | Our idea, in one picture | 1:15 | 4:35 |
| 6 | Why it's novel | 0:50 | 5:25 |
| 7 | How it works | 1:00 | 6:25 |
| 8 | Where the score comes from | 1:15 | 7:40 |
| 9 | Water-filling | 1:20 | 9:00 |
| 10 | How we tested it | 0:40 | 9:40 |
| 11 | Results -- accuracy | 1:30 | 11:10 |
| 12 | Ablation -- allocation | 1:00 | 12:10 |
| 13 | Ablation -- reusing a document | 2:00 | 14:10 |
| 14 | Cost | 1:20 | 15:30 |
| 15 | Ablation -- which part works | 1:00 | 16:30 |
| 16 | Takeaway | 0:50 | 17:20 |
| 17 | Questions | 0:15 | 17:35 |

**Total: ~17.5 min of speaking** in a 20-minute slot. That is deliberate -- an advisor interrupts.

**If you are running long, cut in this order:**
1. Slide 6 (novelty grid) -> one sentence.
2. Slide 15 (which part works) -> skip the table, state the conclusion.
3. Slide 3 (what's out there) -> compress to 20 seconds.

**Never cut:** slides 4, 5, 13, 14. That is the argument.
