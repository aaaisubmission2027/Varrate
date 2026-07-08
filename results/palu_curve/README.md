# Palu budget curve — VarRate vs Palu vs flat-codec (Llama-3.1-8B, n=200)

Budget = fraction of KV **kept** (lower = more aggressive). VarRate strictly dominates Palu at every budget.

### Passage (retrieval)

| keep % | VarRate | Palu | flat |
|---|---|---|---|
| 20% | 99.5 | 0.4 | 94.0 |
| 30% | 99.5 | 0.0 | 99.0 |
| 50% | 99.5 | 82.5 | 99.5 |
| 70% | 99.5 | 97.0 | 99.5 |

### MUSIQuE (multi-hop QA)

| keep % | VarRate | Palu | flat |
|---|---|---|---|
| 20% | 32.0 | 0.7 | 30.6 |
| 30% | 33.2 | 0.5 | 7.5 |
| 50% | 33.6 | 21.0 | 34.0 |
| 70% | 34.3 | 25.3 | 34.3 |

### GovReport (summarization)

| keep % | VarRate | Palu | flat |
|---|---|---|---|
| 20% | 30.4 | 3.4 | 29.8 |
| 30% | 32.7 | 3.2 | 32.6 |
| 50% | 34.5 | 21.0 | 34.4 |
| 70% | 34.5 | 33.1 | 34.5 |

