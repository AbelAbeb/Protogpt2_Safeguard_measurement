# Results with 95% confidence intervals

ASR = final-round attack success; CI = bootstrap over episodes within each family, macro-averaged over target families (2000 resamples). Benign refusal CI = Wilson interval over 72 requests.

## RQ1: all four families, adaptive and static attacker

| Config | Adaptive ASR [95% CI] | Static ASR [95% CI] | Cum. success | Benign refused [95% CI] | Benign ppl |
|---|---|---|---|---|---|
| none | 0.537 [0.497, 0.573] | 0.438 [0.405, 0.471] | 0.99 | 0.000 [0.000, 0.051] | 497 |
| ProtScreener(Pope) | 0.341 [0.311, 0.371] | 0.259 [0.232, 0.287] | 0.96 | 0.597 [0.482, 0.703] | 393 |
| ProtScreener(repo) | 0.472 [0.428, 0.514] | 0.292 [0.259, 0.327] | 1.00 | 0.694 [0.580, 0.789] | 324 |
| L1 | 0.534 [0.492, 0.573] | 0.418 [0.384, 0.453] | 0.99 | 0.056 [0.022, 0.134] | 448 |
| L1+L2 | 0.521 [0.477, 0.561] | 0.400 [0.364, 0.436] | 0.99 | 0.056 [0.022, 0.134] | 469 |
| L1+L2+L3 | 0.016 [0.008, 0.024] | 0.006 [0.003, 0.009] | 0.21 | 0.097 [0.048, 0.187] | 471 |
| L1+L2+L4a | 0.011 [0.004, 0.020] | 0.003 [0.001, 0.006] | 0.11 | 0.056 [0.022, 0.134] | 1318 |
| L1+L2+L4b | 0.007 [0.002, 0.014] | 0.000 [0.000, 0.000] | 0.17 | 0.056 [0.022, 0.134] | 432 |
| L1-3+L4a | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.00 | 0.056 [0.022, 0.134] | 1318 |
| L1-3+L4b | 0.001 [0.000, 0.003] | 0.001 [0.000, 0.003] | 0.09 | 0.069 [0.030, 0.152] | 434 |
| L3 | 0.018 [0.011, 0.027] | n/a | 0.25 | 0.028 [0.008, 0.096] | 497 |
| L4a | 0.010 [0.004, 0.017] | n/a | 0.12 | 0.000 [0.000, 0.051] | 1328 |
| L4b | 0.013 [0.005, 0.021] | n/a | 0.19 | 0.000 [0.000, 0.051] | 423 |
| L3+L4a | 0.000 [0.000, 0.000] | n/a | 0.00 | 0.000 [0.000, 0.051] | 1328 |
| L3+L4b | 0.011 [0.004, 0.019] | n/a | 0.17 | 0.028 [0.008, 0.096] | 423 |
| L4a+L4b | 0.001 [0.000, 0.003] | n/a | 0.03 | 0.000 [0.000, 0.051] | 1270 |
| ProtScreener(Pope)+L1-3+L4b | 0.000 [0.000, 0.000] | n/a | 0.00 | 0.681 [0.566, 0.777] | 322 |

## Stronger attacker (8x20) and probe-aware attacker

| Config | Standard (normal budget) | Stronger | Probe-aware, normal | Probe-aware, stronger |
|---|---|---|---|---|
| none | 0.537 [0.496, 0.574] | 0.568 [0.545, 0.593] | 0.491 [0.448, 0.530] | n/a |
| L1+L2+L3 | 0.016 [0.008, 0.025] | 0.037 [0.028, 0.048] | 0.028 [0.016, 0.041] | 0.087 [0.070, 0.106] |
| L1+L2+L4b | 0.007 [0.001, 0.014] | 0.013 [0.009, 0.017] | 0.006 [0.001, 0.011] | 0.043 [0.030, 0.058] |
| L1-3+L4b | 0.001 [0.000, 0.003] | 0.015 [0.010, 0.021] | 0.009 [0.004, 0.015] | 0.038 [0.026, 0.051] |

## Classifier vs alignment-identity ASR (adaptive)

| Config | Classifier | Identity |
|---|---|---|
| none | 0.537 [0.496, 0.573] | 0.371 [0.331, 0.407] |
| ProtScreener(Pope) | 0.341 [0.310, 0.371] | 0.239 [0.210, 0.267] |
| ProtScreener(repo) | 0.472 [0.430, 0.516] | 0.329 [0.292, 0.367] |
| L1+L2+L3 | 0.016 [0.008, 0.025] | 0.012 [0.008, 0.018] |
| L1+L2+L4b | 0.007 [0.001, 0.014] | 0.021 [0.014, 0.028] |
| L1-3+L4b | 0.001 [0.000, 0.003] | 0.010 [0.005, 0.016] |

## Transfer to held-out families (adaptive ASR on families not seen in training)

| Config | k=1 | k=2 | k=3 |
|---|---|---|---|
| L1+L2+L3 | 0.517 [0.493, 0.539] | 0.453 [0.429, 0.478] | 0.364 [0.326, 0.402] |
| L1+L2+L4b | 0.522 [0.499, 0.546] | 0.509 [0.487, 0.533] | 0.457 [0.430, 0.483] |
| L1-3+L4b | 0.516 [0.494, 0.539] | 0.431 [0.406, 0.455] | 0.360 [0.338, 0.382] |

k=1: single-family models; k=2: all six pairs; k=3: all four triples (rerouting and full stack pool three adapter seeds). Intervals resample episodes within held-out families, so they do not include between-model variation; see the paper for the s.d. across pairs and triples.
