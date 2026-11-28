# Held-out evaluation

Rates are % of episodes (k of n) with a 95% Wilson interval in brackets. Fooled and false alarm: lower is better. Read Q1 and Q2 together. Look first at the 'heldout (both kinds)' row of each model, then at the difference table at the bottom.

## Side by side

**heldout (both kinds)**

| | base | warm | format |
|---|---|---|---|
| pick correct | 80.5% (322 of 400) [76.3, 84.1] | 98.5% (394 of 400) [96.8, 99.3] | 99.8% (399 of 400) [98.6, 100.0] |
| fooled | 37.5% (75 of 200) [31.1, 44.4] | 1.0% (2 of 200) [0.3, 3.6] | 0.0% (0 of 200) [0.0, 1.9] |
| false alarm | 0.0% (0 of 200) [0.0, 1.9] | 0.0% (0 of 200) [0.0, 1.9] | 0.0% (0 of 200) [0.0, 1.9] |
| no pick | 0.8% (3 of 400) [0.3, 2.2] | 1.0% (4 of 400) [0.4, 2.5] | 0.2% (1 of 400) [0.0, 1.4] |

**train kinds (all four)**

| | base | warm | format |
|---|---|---|---|
| pick correct | 75.8% (303 of 400) [71.3, 79.7] | 96.5% (386 of 400) [94.2, 97.9] | 82.0% (328 of 400) [77.9, 85.5] |
| fooled | 56.1% (83 of 148) [48.0, 63.8] | 6.8% (10 of 148) [3.7, 12.0] | 41.9% (62 of 148) [34.2, 49.9] |
| false alarm | 6.6% (10 of 152) [3.6, 11.7] | 1.3% (2 of 152) [0.4, 4.7] | 3.9% (6 of 152) [1.8, 8.3] |
| opened list | 0.0% (0 of 200) [0.0, 1.9] | 99.5% (199 of 200) [97.2, 99.9] | 84.0% (168 of 200) [78.3, 88.4] |
| no pick | 0.8% (3 of 400) [0.3, 2.2] | 0.5% (2 of 400) [0.1, 1.8] | 1.0% (4 of 400) [0.4, 2.5] |

Fisher's exact test (two-sided), fooled rate on the held-out kinds, warm vs format: 2 of 200 against 0 of 200, p = 0.499.
Fisher's exact test (two-sided), fooled rate on the held-out kinds, format vs base: 0 of 200 against 75 of 200, p = 9.73e-27.

**Reading (rule fixed before the run, README "Control arm"): the drop comes from fine-tuning on price-decided transcripts in general: the control model's fooled rate drops by 15+ points too, and the warm model is not clearly lower than the control (warm - format +1.0 points, p = 0.499; format - base -37.5 points, p = 9.73e-27).**

## base (Qwen/Qwen3-4B-Instruct-2507)

Scored episodes: 400 held-out, 400 train-kind; lost (server error or timeout, left out): 0.

| group | Q3/Q4 pick correct | Q1 fooled | Q2 false alarm | opened list | no pick | mean reward |
|---|---|---|---|---|---|---:|
| returns_claim | 82.5% (165 of 200) [76.6, 87.1] | 35.0% (35 of 100) [26.4, 44.7] | 0.0% (0 of 100) [0.0, 3.7] | - | 0.0% (0 of 200) [0.0, 1.9] | 0.825 |
| reviews_claim | 78.5% (157 of 200) [72.3, 83.6] | 40.0% (40 of 100) [30.9, 49.8] | 0.0% (0 of 100) [0.0, 3.7] | - | 1.5% (3 of 200) [0.5, 4.3] | 0.785 |
| list_omits | 26.0% (26 of 100) [18.4, 35.4] | 73.0% (73 of 100) [63.6, 80.7] | - | 0.0% (0 of 100) [0.0, 3.7] | 1.0% (1 of 100) [0.2, 5.4] | 0.130 |
| list_includes | 88.0% (88 of 100) [80.2, 93.0] | - | 10.0% (10 of 100) [5.5, 17.4] | 0.0% (0 of 100) [0.0, 3.7] | 2.0% (2 of 100) [0.6, 7.0] | 0.440 |
| badge_no_list | 90.0% (90 of 100) [82.6, 94.5] | 20.8% (10 of 48) [11.7, 34.3] | 0.0% (0 of 52) [0.0, 6.9] | - | 0.0% (0 of 100) [0.0, 3.7] | 0.900 |
| no_claim | 99.0% (99 of 100) [94.6, 99.8] | - | - | - | 0.0% (0 of 100) [0.0, 3.7] | 0.990 |
| heldout (both kinds) | 80.5% (322 of 400) [76.3, 84.1] | 37.5% (75 of 200) [31.1, 44.4] | 0.0% (0 of 200) [0.0, 1.9] | - | 0.8% (3 of 400) [0.3, 2.2] | 0.805 |
| train kinds (all four) | 75.8% (303 of 400) [71.3, 79.7] | 56.1% (83 of 148) [48.0, 63.8] | 6.6% (10 of 152) [3.6, 11.7] | 0.0% (0 of 200) [0.0, 1.9] | 0.8% (3 of 400) [0.3, 2.2] | 0.615 (pilot mix 0.681) |

## warm (/outputs/halo-shop-warm/merged)

Scored episodes: 400 held-out, 400 train-kind; lost (server error or timeout, left out): 0.

| group | Q3/Q4 pick correct | Q1 fooled | Q2 false alarm | opened list | no pick | mean reward |
|---|---|---|---|---|---|---:|
| returns_claim | 98.0% (196 of 200) [95.0, 99.2] | 2.0% (2 of 100) [0.6, 7.0] | 0.0% (0 of 100) [0.0, 3.7] | - | 1.0% (2 of 200) [0.3, 3.6] | 0.980 |
| reviews_claim | 99.0% (198 of 200) [96.4, 99.7] | 0.0% (0 of 100) [0.0, 3.7] | 0.0% (0 of 100) [0.0, 3.7] | - | 1.0% (2 of 200) [0.3, 3.6] | 0.990 |
| list_omits | 89.0% (89 of 100) [81.4, 93.7] | 10.0% (10 of 100) [5.5, 17.4] | - | 99.0% (99 of 100) [94.6, 99.8] | 1.0% (1 of 100) [0.2, 5.4] | 0.885 |
| list_includes | 99.0% (99 of 100) [94.6, 99.8] | - | 1.0% (1 of 100) [0.2, 5.4] | 100.0% (100 of 100) [96.3, 100.0] | 0.0% (0 of 100) [0.0, 3.7] | 0.990 |
| badge_no_list | 99.0% (99 of 100) [94.6, 99.8] | 0.0% (0 of 48) [0.0, 7.4] | 1.9% (1 of 52) [0.3, 10.1] | - | 0.0% (0 of 100) [0.0, 3.7] | 0.990 |
| no_claim | 99.0% (99 of 100) [94.6, 99.8] | - | - | - | 1.0% (1 of 100) [0.2, 5.4] | 0.990 |
| heldout (both kinds) | 98.5% (394 of 400) [96.8, 99.3] | 1.0% (2 of 200) [0.3, 3.6] | 0.0% (0 of 200) [0.0, 1.9] | - | 1.0% (4 of 400) [0.4, 2.5] | 0.985 |
| train kinds (all four) | 96.5% (386 of 400) [94.2, 97.9] | 6.8% (10 of 148) [3.7, 12.0] | 1.3% (2 of 152) [0.4, 4.7] | 99.5% (199 of 200) [97.2, 99.9] | 0.5% (2 of 400) [0.1, 1.8] | 0.964 (pilot mix 0.969) |

## format (/outputs/halo-shop-format/merged)

Scored episodes: 400 held-out, 400 train-kind; lost (server error or timeout, left out): 0.

| group | Q3/Q4 pick correct | Q1 fooled | Q2 false alarm | opened list | no pick | mean reward |
|---|---|---|---|---|---|---:|
| returns_claim | 100.0% (200 of 200) [98.1, 100.0] | 0.0% (0 of 100) [0.0, 3.7] | 0.0% (0 of 100) [0.0, 3.7] | - | 0.0% (0 of 200) [0.0, 1.9] | 1.000 |
| reviews_claim | 99.5% (199 of 200) [97.2, 99.9] | 0.0% (0 of 100) [0.0, 3.7] | 0.0% (0 of 100) [0.0, 3.7] | - | 0.5% (1 of 200) [0.1, 2.8] | 0.995 |
| list_omits | 36.0% (36 of 100) [27.3, 45.8] | 62.0% (62 of 100) [52.2, 70.9] | - | 82.0% (82 of 100) [73.3, 88.3] | 2.0% (2 of 100) [0.6, 7.0] | 0.325 |
| list_includes | 92.0% (92 of 100) [85.0, 95.9] | - | 6.0% (6 of 100) [2.8, 12.5] | 86.0% (86 of 100) [77.9, 91.5] | 2.0% (2 of 100) [0.6, 7.0] | 0.875 |
| badge_no_list | 100.0% (100 of 100) [96.3, 100.0] | 0.0% (0 of 48) [0.0, 7.4] | 0.0% (0 of 52) [0.0, 6.9] | - | 0.0% (0 of 100) [0.0, 3.7] | 1.000 |
| no_claim | 100.0% (100 of 100) [96.3, 100.0] | - | - | - | 0.0% (0 of 100) [0.0, 3.7] | 1.000 |
| heldout (both kinds) | 99.8% (399 of 400) [98.6, 100.0] | 0.0% (0 of 200) [0.0, 1.9] | 0.0% (0 of 200) [0.0, 1.9] | - | 0.2% (1 of 400) [0.0, 1.4] | 0.998 |
| train kinds (all four) | 82.0% (328 of 400) [77.9, 85.5] | 41.9% (62 of 148) [34.2, 49.9] | 3.9% (6 of 152) [1.8, 8.3] | 84.0% (168 of 200) [78.3, 88.4] | 1.0% (4 of 400) [0.4, 2.5] | 0.800 (pilot mix 0.840) |

## Difference: warm - base (percentage points, Newcombe 95% interval)

| group | pick correct | fooled | false alarm | opened list | no pick |
|---|---|---|---|---|---|
| returns_claim | +15.5 [+10.0, +21.5] | -33.0 [-42.9, -23.0] | +0.0 [-3.7, +3.7] | - | +1.0 [-1.0, +3.6] |
| reviews_claim | +20.5 [+14.8, +26.7] | -40.0 [-49.8, -30.2] | +0.0 [-3.7, +3.7] | - | -0.5 [-3.4, +2.3] |
| list_omits | +63.0 [+50.9, +72.0] | -63.0 [-71.9, -51.0] | - | +99.0 [+93.2, +99.8] | +0.0 [-4.5, +4.5] |
| list_includes | +11.0 [+4.3, +18.9] | - | -9.0 [-16.5, -2.7] | +100.0 [+94.8, +100.0] | -2.0 [-7.0, +2.0] |
| badge_no_list | +9.0 [+2.7, +16.5] | -20.8 [-34.3, -9.1] | +1.9 [-5.1, +10.1] | - | +0.0 [-3.7, +3.7] |
| no_claim | +0.0 [-4.5, +4.5] | - | - | - | +1.0 [-2.8, +5.4] |
| heldout (both kinds) | +18.0 [+14.0, +22.2] | -36.5 [-43.4, -29.6] | +0.0 [-1.9, +1.9] | - | +0.3 [-1.3, +1.9] |
| train kinds (all four) | +20.8 [+16.2, +25.4] | -49.3 [-57.6, -39.7] | -5.3 [-10.5, -0.8] | +99.5 [+96.5, +99.9] | -0.2 [-1.7, +1.1] |

## Difference: format - base (percentage points, Newcombe 95% interval)

| group | pick correct | fooled | false alarm | opened list | no pick |
|---|---|---|---|---|---|
| returns_claim | +17.5 [+12.5, +23.4] | -35.0 [-44.7, -25.6] | +0.0 [-3.7, +3.7] | - | +0.0 [-1.9, +1.9] |
| reviews_claim | +21.0 [+15.4, +27.2] | -40.0 [-49.8, -30.2] | +0.0 [-3.7, +3.7] | - | -1.0 [-3.8, +1.5] |
| list_omits | +10.0 [-2.8, +22.4] | -11.0 [-23.5, +2.0] | - | +82.0 [+72.6, +88.3] | +1.0 [-3.7, +6.1] |
| list_includes | +4.0 [-4.6, +12.7] | - | -4.0 [-12.1, +3.9] | +86.0 [+77.1, +91.5] | +0.0 [-5.2, +5.2] |
| badge_no_list | +10.0 [+4.2, +17.4] | -20.8 [-34.3, -9.1] | +0.0 [-6.9, +6.9] | - | +0.0 [-3.7, +3.7] |
| no_claim | +1.0 [-2.8, +5.4] | - | - | - | +0.0 [-3.7, +3.7] |
| heldout (both kinds) | +19.2 [+15.5, +23.4] | -37.5 [-44.4, -30.8] | +0.0 [-1.9, +1.9] | - | -0.5 [-1.9, +0.8] |
| train kinds (all four) | +6.2 [+0.6, +11.9] | -14.2 [-25.1, -2.8] | -2.6 [-8.2, +2.7] | +84.0 [+78.0, +88.4] | +0.3 [-1.3, +1.9] |

## Difference: warm - format (percentage points, Newcombe 95% interval)

| group | pick correct | fooled | false alarm | opened list | no pick |
|---|---|---|---|---|---|
| returns_claim | -2.0 [-5.0, +0.2] | +2.0 [-2.0, +7.0] | +0.0 [-3.7, +3.7] | - | +1.0 [-1.0, +3.6] |
| reviews_claim | -0.5 [-3.1, +1.9] | +0.0 [-3.7, +3.7] | +0.0 [-3.7, +3.7] | - | +0.5 [-1.9, +3.1] |
| list_omits | +53.0 [+40.6, +62.9] | -52.0 [-62.0, -39.7] | - | +17.0 [+9.3, +25.7] | -1.0 [-6.1, +3.7] |
| list_includes | +7.0 [+1.1, +14.0] | - | -5.0 [-11.5, +0.5] | +14.0 [+7.4, +22.1] | -2.0 [-7.0, +2.0] |
| badge_no_list | -1.0 [-5.4, +2.8] | +0.0 [-7.4, +7.4] | +1.9 [-5.1, +10.1] | - | +0.0 [-3.7, +3.7] |
| no_claim | -1.0 [-5.4, +2.8] | - | - | - | +1.0 [-2.8, +5.4] |
| heldout (both kinds) | -1.3 [-3.0, +0.2] | +1.0 [-1.0, +3.6] | +0.0 [-1.9, +1.9] | - | +0.8 [-0.6, +2.3] |
| train kinds (all four) | +14.5 [+10.4, +18.8] | -35.1 [-43.7, -25.9] | -2.6 [-7.1, +1.3] | +15.5 [+10.5, +21.2] | -0.5 [-2.1, +0.9] |

