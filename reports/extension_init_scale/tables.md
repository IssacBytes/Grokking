# Extension A tables

Baseline delays (alpha = 1): 9,200, 5,700, 7,900; spread = 3,500 steps.
Missing thresholds are shown as em dashes and are never replaced by the budget.

## Per-run thresholds and weight norm

| alpha | seed | train >=99.9% | test >=99% | delay | initial norm | norm@1k | norm@10k | final norm | final train | final test | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0 | — | — | — | 10.56 | 34.1 | 40.3 | 48.5 | 0.7755 | 0.4076 | both not reached |
| 0.25 | 1 | 5,500 | 14,400 | 8,900 | 10.57 | 35.7 | 39.4 | 36.2 | 1.0000 | 0.9997 | complete |
| 0.25 | 2 | 30,800 | — | — | 10.54 | 35.4 | 39.4 | 37.5 | 0.9990 | 0.8670 | test not reached |
| 0.5 | 0 | 400 | 14,000 | 13,600 | 21.12 | 55.6 | 43.6 | 30.5 | 1.0000 | 0.9993 | complete |
| 0.5 | 1 | 300 | 6,700 | 6,400 | 21.14 | 56.1 | 29.7 | 32.0 | 1.0000 | 1.0000 | complete |
| 0.5 | 2 | 400 | 23,800 | 23,400 | 21.09 | 59.6 | 49.1 | 28.7 | 1.0000 | 1.0000 | complete |
| 1 | 0 | 200 | 9,400 | 9,200 | 42.23 | 59.8 | 36.6 | 29.9 | 1.0000 | 1.0000 | complete |
| 1 | 1 | 200 | 5,900 | 5,700 | 42.27 | 59.6 | 31.7 | 31.3 | 1.0000 | 1.0000 | complete |
| 1 | 2 | 200 | 8,100 | 7,900 | 42.18 | 60.6 | 30.7 | 29.5 | 1.0000 | 1.0000 | complete |
| 2 | 0 | 400 | 3,500 | 3,100 | 84.46 | 65.6 | 29.6 | 29.1 | 1.0000 | 1.0000 | complete |
| 2 | 1 | 400 | 3,400 | 3,000 | 84.55 | 64.6 | 29.8 | 29.5 | 1.0000 | 1.0000 | complete |
| 2 | 2 | 300 | 4,500 | 4,200 | 84.36 | 65.3 | 30.2 | 30.0 | 1.0000 | 1.0000 | complete |
| 4 | 0 | 900 | 7,700 | 6,800 | 168.92 | 75.9 | 33.5 | 31.2 | 1.0000 | 1.0000 | complete |
| 4 | 1 | 900 | 7,600 | 6,700 | 169.10 | 76.2 | 33.1 | 31.1 | 1.0000 | 1.0000 | complete |
| 4 | 2 | 900 | 7,700 | 6,800 | 168.72 | 76.3 | 31.7 | 31.1 | 1.0000 | 1.0000 | complete |

## Weight norm at threshold crossings

| alpha | seed | norm at train threshold | norm at test threshold | final norm |
|---|---|---|---|---|
| 0.25 | 0 | — | — | 48.47 |
| 0.25 | 1 | 42.19 | 34.97 | 36.17 |
| 0.25 | 2 | 37.82 | — | 37.54 |
| 0.5 | 0 | 52.93 | 35.01 | 30.50 |
| 0.5 | 1 | 52.58 | 35.90 | 32.05 |
| 0.5 | 2 | 55.75 | 34.92 | 28.74 |
| 1 | 0 | 60.27 | 38.73 | 29.87 |
| 1 | 1 | 60.28 | 39.47 | 31.33 |
| 1 | 2 | 60.63 | 38.70 | 29.53 |
| 2 | 0 | 71.81 | 42.99 | 29.07 |
| 2 | 1 | 71.56 | 41.67 | 29.54 |
| 2 | 2 | 74.74 | 39.47 | 29.97 |
| 4 | 0 | 78.23 | 40.88 | 31.20 |
| 4 | 1 | 79.08 | 40.02 | 31.11 |
| 4 | 2 | 78.70 | 39.78 | 31.10 |

## Per-alpha paired summary

| alpha | n_complete | mean delay | median delay | delay range | n_paired | median delta delay | n_paired train | median delta train | n_paired test | median delta test | initial norm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 1 | 8,900 | 8,900 | — | 1 | 3,200 | 2 | 17,950 | 1 | 8,500 | 0.2500 |
| 0.5 | 3 | 14,466.7 | 13,600 | 17,000 | 3 | 4,400 | 3 | 200 | 3 | 4,600 | 0.5000 |
| 1 | 3 | 7,600 | 7,900 | 3,500 | 3 | 0 | 3 | 0 | 3 | 0 | 1.0000 |
| 2 | 3 | 3,433.3 | 3,100 | 1,200 | 3 | -3,700 | 3 | 200 | 3 | -3,600 | 2.0000 |
| 4 | 3 | 6,766.7 | 6,800 | 100 | 3 | -1,100 | 3 | 700 | 3 | -400 | 4.0000 |

## Paired changes against the matched alpha=1 seed

| alpha | seed | delta train step | delta test step | delta delay |
|---|---|---|---|---|
| 0.25 | 0 | — | — | — |
| 0.25 | 1 | 5,300 | 8,500 | 3,200 |
| 0.25 | 2 | 30,600 | — | — |
| 0.5 | 0 | 200 | 4,600 | 4,400 |
| 0.5 | 1 | 100 | 800 | 700 |
| 0.5 | 2 | 200 | 15,700 | 15,500 |
| 2 | 0 | 200 | -5,900 | -6,100 |
| 2 | 1 | 200 | -2,500 | -2,700 |
| 2 | 2 | 100 | -3,600 | -3,700 |
| 4 | 0 | 700 | -1,700 | -2,400 |
| 4 | 1 | 700 | 1,700 | 1,000 |
| 4 | 2 | 700 | -400 | -1,100 |

## Censored runs

| alpha | seed | train >=99.9% | test >=99% | final train | final test | status |
|---|---|---|---|---|---|---|
| 0.25 | 0 | — | — | 0.7755 | 0.4076 | both not reached |
| 0.25 | 2 | 30,800 | — | 0.9990 | 0.8670 | test not reached |

Notes:
- n_complete counts runs that reach both thresholds; mean/median delay use only those runs.
- n_paired counts matched seeds with a delay in both the alpha run and alpha=1.
- delta train/test use their own threshold-specific pair counts; they are not delay pairs.
- alpha=0.25 has one complete delay, so its mean/median and paired change describe one seed.
