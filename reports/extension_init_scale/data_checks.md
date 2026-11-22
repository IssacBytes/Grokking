# Extension A data checks

Loaded 15 required runs: 12 extension runs and 3 shared alpha=1 baselines.
Every metrics.csv has 401 evaluations at steps 0..40000 every 100.
All configs passed the protocol checks (fraction=0.3, steps=40000, eval_every=100).

| alpha | seed | initial norm | matched baseline norm | ratio | expected | 114/113 thresholds | status |
|---|---|---|---|---|---|---|---|
| 0.25 | 0 | 10.557515 | 42.230062 | 0.250000 | 0.25 | match | both not reached |
| 0.25 | 1 | 10.568488 | 42.273950 | 0.250000 | 0.25 | match | complete |
| 0.25 | 2 | 10.544903 | 42.179612 | 0.250000 | 0.25 | match | test not reached |
| 0.5 | 0 | 21.115031 | 42.230062 | 0.500000 | 0.5 | match | complete |
| 0.5 | 1 | 21.136975 | 42.273950 | 0.500000 | 0.5 | match | complete |
| 0.5 | 2 | 21.089806 | 42.179612 | 0.500000 | 0.5 | match | complete |
| 1 | 0 | 42.230062 | 42.230062 | 1.000000 | 1 | match | complete |
| 1 | 1 | 42.273950 | 42.273950 | 1.000000 | 1 | match | complete |
| 1 | 2 | 42.179612 | 42.179612 | 1.000000 | 1 | match | complete |
| 2 | 0 | 84.460124 | 42.230062 | 2.000000 | 2 | match | complete |
| 2 | 1 | 84.547901 | 42.273950 | 2.000000 | 2 | match | complete |
| 2 | 2 | 84.359224 | 42.179612 | 2.000000 | 2 | match | complete |
| 4 | 0 | 168.920248 | 42.230062 | 4.000000 | 4 | match | complete |
| 4 | 1 | 169.095801 | 42.273950 | 4.000000 | 4 | match | complete |
| 4 | 2 | 168.718449 | 42.179612 | 4.000000 | 4 | match | complete |

114-class vs 113-class threshold mismatches: 0.
Baseline delays (alpha = 1): 9,200, 5,700, 7,900; spread = 3,500 steps.
The other nine replication runs (25/35/40%) are outside the Extension A analysis.
