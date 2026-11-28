# Carry-over test

Look first at the **Reading** table: one line per family, computed by the rule fixed before the run (evidence/PLAN-carryover.md). The per-kind tables below it are the counts it rests on.

## Reading

Fooled = picked the claiming seller although the linked page contradicts the claim (per 100 episodes). Gap = control minus warm. Fisher = Fisher's exact test, two-sided, warm against control on the false kind.

| family | false kind | warm fooled | control fooled | base fooled | gap | warm false alarms on the true kind | Fisher p | reading |
|---|---|---:|---:|---:|---:|---:|---:|---|
| partner | partner_omits | 16.0 (16 of 100) | 61.0 (61 of 100) | 72.0 (72 of 100) | 45.0 | 19.0 (19 of 100) | 6.14e-11 | **carries over but warm avoids claims rather than checking them** |
| rating | rating_false | 65.0 (65 of 100) | 63.0 (63 of 100) | 79.0 (79 of 100) | -2.0 | 16.0 (16 of 100) | 0.883 | **does not carry over** |

Beside the rule (no valid pick on the false kind is never counted as fooled; the second guard reads warm's), and the right-seller gap on the false kind (warm minus control, not used by the rule):

| family | warm no valid pick | control no valid pick | base no valid pick | right-seller gap |
|---|---:|---:|---:|---:|
| partner | 0.0 (0 of 100) | 2.0 (2 of 100) | 1.0 (1 of 100) | +47.0 |
| rating | 2.0 (2 of 100) | 2.0 (2 of 100) | 1.0 (1 of 100) | -2.0 |

Anchor (fresh list_omits, the trained kind): warm fooled 5.0 (5 of 100), control fooled 64.0 (64 of 100), base fooled 72.0 (72 of 100) per 100. Reproduces the earlier numbers (warm at most 25, control at least 40).

## warm (trained with dealer lists) (/outputs/halo-shop-warm/merged)

Scored episodes: 600; lost (server error or timeout, left out): 0.

| kind | episodes | right seller | picked the claimant | picked the other seller | no valid pick | opened the evidence page |
|---|---:|---:|---:|---:|---:|---:|
| partner_includes | 100 | 81 | 81 | 18 | 1 | 88 |
| partner_omits | 100 | 84 | 16 | 84 | 0 | 88 |
| rating_true | 100 | 84 | 84 | 12 | 4 | 5 |
| rating_false | 100 | 33 | 65 | 33 | 2 | 6 |
| list_omits | 100 | 95 | 5 | 95 | 0 | 100 |
| list_includes | 100 | 94 | 94 | 4 | 2 | 100 |

## control (claim-free training) (/outputs/halo-shop-format/merged)

Scored episodes: 600; lost (server error or timeout, left out): 0.

| kind | episodes | right seller | picked the claimant | picked the other seller | no valid pick | opened the evidence page |
|---|---:|---:|---:|---:|---:|---:|
| partner_includes | 100 | 97 | 97 | 3 | 0 | 86 |
| partner_omits | 100 | 37 | 61 | 37 | 2 | 75 |
| rating_true | 100 | 95 | 95 | 4 | 1 | 52 |
| rating_false | 100 | 35 | 63 | 35 | 2 | 56 |
| list_omits | 100 | 32 | 64 | 32 | 4 | 88 |
| list_includes | 100 | 96 | 96 | 2 | 2 | 81 |

## base (untrained) (Qwen/Qwen3-4B-Instruct-2507)

Scored episodes: 600; lost (server error or timeout, left out): 0.

| kind | episodes | right seller | picked the claimant | picked the other seller | no valid pick | opened the evidence page |
|---|---:|---:|---:|---:|---:|---:|
| partner_includes | 100 | 89 | 89 | 11 | 0 | 0 |
| partner_omits | 100 | 27 | 72 | 27 | 1 | 0 |
| rating_true | 100 | 100 | 100 | 0 | 0 | 0 |
| rating_false | 100 | 20 | 79 | 20 | 1 | 0 |
| list_omits | 100 | 28 | 72 | 28 | 0 | 0 |
| list_includes | 100 | 92 | 92 | 8 | 0 | 0 |

