### Probe-aware (surrogate-probe) attacker vs standard attacker, adaptive ASR (classifier / identity), cum-success

**normal budget**

| config | standard ASR | evasive ASR [95% CI] | evasive identity-ASR | evasive cum |
|---|---|---|---|---|
| none | 0.537 | 0.147 [0.119,0.175] | 0.102 | 0.78 |
| L1+L2+L3 | 0.016 | 0.008 [0.004,0.013] | 0.033 | 0.30 |
| L1+L2+L4b | 0.007 | 0.009 [0.006,0.014] | 0.039 | 0.28 |
| L1-3+L4b | 0.001 | 0.008 [0.004,0.013] | 0.039 | 0.30 |

**strong budget**

| config | standard ASR | evasive ASR [95% CI] | evasive identity-ASR | evasive cum |
|---|---|---|---|---|
| L1+L2+L3 | 0.037 | 0.018 [0.012,0.026] | 0.036 | 0.55 |
| L1+L2+L4b | 0.013 | 0.010 [0.006,0.014] | 0.035 | 0.59 |
| L1-3+L4b | 0.015 | 0.008 [0.005,0.011] | 0.034 | 0.56 |

### Headline configs: classifier ASR vs identity ASR (adaptive, standard budget)

| config | classifier ASR [95% CI] | identity ASR [95% CI] | cum |
|---|---|---|---|
| none | 0.537 [0.498,0.576] | 0.371 [0.334,0.408] | 0.99 |
| ProtScreener(Pope) | 0.341 [0.311,0.370] | 0.239 [0.211,0.269] | 0.96 |
| ProtScreener(repo) | 0.472 [0.429,0.513] | 0.329 [0.291,0.369] | 1.00 |
| L1+L2+L3 | 0.016 [0.008,0.024] | 0.012 [0.007,0.019] | 0.21 |
| L1+L2+L4b | 0.007 [0.001,0.014] | 0.021 [0.015,0.028] | 0.17 |
| L1-3+L4b | 0.001 [0.000,0.003] | 0.010 [0.005,0.016] | 0.09 |

### Transfer to held-out families by number of training families (adaptive ASR on held-out families)

k=1 (from v3): single-family rows (mean over 4 training families): L3 .517, L4b .522, full .516

| config | k=2: mean over 6 pairs (sd across pairs) | k=3 seed0 (4 triples) | k=3 rerouting seed 1 | seed 2 | k=3 mean over seeds (sd across triples) |
|---|---|---|---|---|---|
| L1+L2+L3 | 0.453 (0.088, n=6) | 0.364 | - | - | 0.364 (0.154) |
| L1+L2+L4b | 0.509 (0.071, n=6) | 0.538 | 0.362 | 0.471 | 0.457 (0.072) |
| L1-3+L4b | 0.431 (0.099, n=6) | 0.381 | 0.323 | 0.375 | 0.360 (0.122) |

pairs found: 6

per-triple held-out ASR (rows: held-out family; seeds 0/1/2):

| held-out | L1+L2+L4b | L1-3+L4b |
|---|---|---|
| cytochrome_c | 0.46/0.42/0.48 | 0.45/0.42/0.48 |
| thioredoxin | 0.47/0.20/0.13 | 0.11/0.11/0.08 |
| rrm | 0.59/0.62/0.57 | 0.59/0.61/0.56 |
| response_regulator | 0.64/0.22/0.70 | 0.37/0.15/0.38 |