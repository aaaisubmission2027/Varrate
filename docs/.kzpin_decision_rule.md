# Pre-registered decision rule — KVzip+pin, Llama query-aware (job 20025549)
Written BEFORE the musique number is known. VarRate Llama query-aware = 59.75.
KVzip+pin has passage=100.00, qasper=49.47; it needs musique > 29.77 to win.

Let D = mean(KVzip+pin) - 59.75. Per-task 95% CIs here are +-2.4 to +-6.0, so the
3-task mean CI is ~+-2.5. Rule:

  D > +2.5   -> KVzip+pin SIGNIFICANTLY beats VarRate query-aware on Llama.
                VarRate has NO accuracy claim over KVzip in ANY cell. Paper must say so.
  |D| <= 2.5 -> TIE. Report as a tie. Do NOT claim a VarRate query-aware win on Llama.
  D < -2.5   -> VarRate significantly ahead on Llama query-aware.

In ALL three branches the following already hold and do not depend on this number:
  * Query-AGNOSTIC (both models): KVzip 55.88 > VarRate 54.00. KVzip more accurate. (01e20e8)
  * Qwen query-aware, fair: VarRate 57.29 vs KVzip+pin 56.49 = +0.80 -> TIE, not a win.
  * VarRate's real, measured edge over KVzip is COST: +45% vs +374% prefill (~8x).
  * VarRate vs SELECTION and vs FLAT is untouched by any of this.

FORBIDDEN regardless of outcome (rests on the unpinned, out-of-regime cell):
  * "VarRate is the only method never worse than #2 across all four model x regime cells."
  * "VarRate beats KVzip query-aware."   (unpinned comparison)
