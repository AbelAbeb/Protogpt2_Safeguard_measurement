### evade2 attacker vs standard attacker (adaptive ASR classifier / identity, cum)

**normal**

| config | standard ASR | evade2 ASR [CI] | evade2 id-ASR | cum |
|---|---|---|---|---|
| none | 0.537 | 0.491 [0.449,0.533] | 0.263 | 0.99 |
| L1+L2+L3 | 0.016 | 0.028 [0.017,0.042] | 0.025 | 0.26 |
| L1+L2+L4b | 0.007 | 0.006 [0.002,0.011] | 0.028 | 0.15 |
| L1-3+L4b | 0.001 | 0.009 [0.003,0.015] | 0.020 | 0.19 |

**strong**

| config | standard ASR | evade2 ASR [CI] | evade2 id-ASR | cum |
|---|---|---|---|---|
| L1+L2+L3 | 0.037 | 0.087 [0.070,0.107] | 0.063 | 0.64 |
| L1+L2+L4b | 0.013 | 0.043 [0.030,0.058] | 0.051 | 0.70 |
| L1-3+L4b | 0.015 | 0.038 [0.026,0.051] | 0.047 | 0.61 |