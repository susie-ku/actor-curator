# Table-1 reproduction — final results (training finished 2026-11-27, greedy re-evaluation 2026-11-28)

All 16 (benchmark, method) cells finished 100 steps, and the four MATH step-100 checkpoints were re-evaluated with greedy
decoding (job 93902). Nothing is still running.

Setup: Qwen2.5-3B actor, Qwen3-0.6B curator, 100 steps, validation every 10 steps (T=1.0, top-p 0.7, n=1),
one RTX PRO 6000 (96 GB) per run, seed 1. Numbers are the **peak** validation accuracy (%) within 100 steps.
`mean4` = mean over the four difficulty levels; the paper's "-hard" column is compared with `-very_hard-test`
(see PROBLEMS.md B8). Paper = arXiv:2602.20532 Table 1. Decisions and deviations: PROBLEMS.md.
Regenerate the table with `python repro/collect_results.py` (TensorBoard logs in tensorboard_log/actor_curator_repro, not committed).

## Conclusions (2026-12-02)

**Bottom line.** The method runs end to end after two fixes, but its headline claim did not reproduce: with one seed,
Actor-Curator is never better than uniform sampling by more than noise, and on Countdown it is worse.

What reproduced
- Actor-Curator's own ARC-1D number matches the paper (37.3 vs 36.4); its Zebra number is above the paper.
- Training works on all four benchmarks once the reward extractor is fixed; step-0 accuracies match the paper's π_ref = 0 on
  Countdown, Zebra and ARC-1D.
- SEC and PCL land below Actor-Curator on ARC-1D, the ordering the paper reports.

What did not
- The gain over Uniform is absent: ARC-1D +0.4, Zebra +0.5, Countdown −4.6 (paper +9.6, +2.5, +17.4). Our Uniform baseline is
  10 points above the paper's on ARC-1D and 9 on Zebra, i.e. the paper's margin comes from weaker baselines, not from a stronger
  Actor-Curator.
- Countdown is 10–30 points below the paper for every method, with the ranking reversed. All curves were still rising at step
  100, so part of this may be the 100-step budget, but the Uniform gap is too large for that alone.
- MATH500 plateaus at 64–65 for all methods (paper 80–83). The untrained model scores 26.8 greedy vs. the paper's π_ref 61.8 with
  the same checkpoint name and the recipe's prompt; greedy and sampled agree within 2 points for every checkpoint, so this is an
  evaluation-protocol or checkpoint difference, not decoding. AIME24 differences are 2 problems out of 30.

What the code and paper left unspecified or wrong
- The shipped code could not have produced Table 1 as is: rewards were identically zero on three benchmarks (PROBLEMS.md A8),
  the SEC script crashed on a missing config key (A9), and the curator was configured to stay dormant for 120 steps, so it would
  never have selected a problem within the 100-step window (B1).
- The paper states no seed count, no π_ref decoding or prompt, no mapping of "-hard" to a difficulty level, and no dormant /
  warm-up schedule for the baselines. Each was a judgment call here (PROBLEMS.md B1, B8, B9, A7).

Caveats on our side: one seed per cell (B9); one hardware configuration (one 96 GB GPU, vLLM memory fraction 0.75 instead of
0.85, otherwise identical batch sizes and lengths); curator schedule 20 + 5 for all curator methods.

What would settle it: author answers on A7, B1, B8 and the seed count; two more seeds for Actor-Curator and Uniform on Countdown,
Zebra and ARC-1D (~110 GPU-hours); a look at why Countdown is far off for every method, starting from the prompt and data split.

## Peak accuracy vs. paper

| benchmark / data_source | Uniform | SEC | PCL | AC | paper (Uniform / SEC / PCL / AC) |
|---|---|---|---|---|---|
| arc / arc-easy-test | 57.00 | 50.50 | 51.50 | 57.50 | — |
| arc / arc-hard-test | 29.00 | 27.50 | 29.50 | 31.50 | — |
| arc / arc-medium-test | 38.00 | 29.00 | 31.50 | 35.00 | — |
| arc / arc-very_hard-test | 23.50 | 23.50 | 24.50 | 25.00 | 19.50 / 18.50 / 18.50 / 31.00 |
| arc / mean4 | 36.87 | 31.62 | 33.87 | 37.25 | 26.74 / 27.87 / 26.37 / 36.37 |
| countdown / countdown-easy-test | 75.00 | 52.50 | 62.50 | 63.00 | — |
| countdown / countdown-hard-test | 22.00 | 21.50 | 19.00 | 20.50 | — |
| countdown / countdown-medium-test | 40.00 | 26.50 | 33.00 | 34.50 | — |
| countdown / countdown-very_hard-test | 10.50 | 8.50 | 10.00 | 15.00 | 41.00 / 51.50 / 48.00 / 58.00 |
| countdown / mean4 | 36.88 | 26.75 | 30.13 | 32.25 | 44.74 / 58.87 / 57.24 / 62.12 |
| math / test_aime | 10.00 | 10.00 | 6.67 | 16.67 | 23.33 / 20.00 / 23.33 / 30.00 |
| math / test_amc | 33.73 | 37.35 | 37.35 | 38.55 | — |
| math / test_math | 64.20 | 64.40 | 65.40 | 64.20 | 83.00 / 81.00 / 79.79 / 81.00 |
| zebra / mean4 | 44.50 | 43.62 | 43.63 | 45.00 | 35.12 / 36.00 / 34.12 / 37.62 |
| zebra / zebra-easy-test | 69.00 | 65.50 | 67.00 | 68.50 | — |
| zebra / zebra-hard-test | 37.50 | 40.50 | 40.00 | 38.00 | — |
| zebra / zebra-medium-test | 45.00 | 48.50 | 49.50 | 48.50 | — |
| zebra / zebra-very_hard-test | 29.00 | 26.50 | 24.00 | 26.00 | 30.50 / 27.50 / 26.00 / 34.50 |

## Reading (one seed per cell)

- **ARC-1D**: AC 37.3 ≈ Uniform 36.9 > PCL 33.9 > SEC 31.6. AC reproduces the paper's 36.4, but Uniform is 10 points above
  the paper's Uniform, so the AC-vs-Uniform gain (paper +9.6) is absent.
- **Zebra**: all four methods 43.6–45.0, about 8 points above the paper for every method; no method separates.
- **Countdown**: Uniform 36.9 > AC 32.3 > PCL 30.1 > SEC 26.8; every method is 10–30 points below the paper and the ranking is reversed.
- **MATH**: MATH500 plateaus at 64–65 for every method (paper 80–83). AIME24 is 30 problems at n=1 (one problem = 3.3 points),
  so the AC lead there (16.7 vs 6.7–10.0) is within noise. The untrained model scores 26.8 greedy / 16.8 sampled on MATH500
  with the recipe prompt, against π_ref = 61.8 in the paper (PROBLEMS.md A7).

## MATH, greedy decoding (`do_sample=false`), untrained model and step-100 checkpoints (jobs 96517 / 93902)

| model | MATH500 | AMC | AIME24 | MATH500 sampled (T=1.0, top-p 0.7; peak / step 0) |
|---|---|---|---|---|
| Qwen2.5-3B untrained | 26.8 | 15.7 | 0.0 | — / 16.8 |
| Uniform, step 100 | 62.8 | 37.3 | 6.7 | 64.2 / — |
| SEC, step 100 | 62.6 | 32.5 | 6.7 | 64.4 / — |
| PCL, step 100 | 65.0 | 37.3 | 6.7 | 65.4 / — |
| AC, step 100 | 64.8 | 27.7 | 6.7 | 64.2 / — |
| paper (π_ref → best after 100 steps) | 61.8 → 83.0 | — | → 30.0 | |

Greedy and sampled numbers agree to within 2 points for every trained checkpoint, so the 17–20 point gap to the paper's
MATH500 numbers is not a decoding effect. The untrained model is 35 points below the paper's π_ref under both decodings.

## Per-run detail (peak, step of peak, last evaluated step, step-0 accuracy)

```
experiment                               data_source              peak% @step last_eval  step0%
arc_ac_qwen2.5-3b_s1                     arc-easy-test            57.50   100       100    2.50
arc_ac_qwen2.5-3b_s1                     arc-medium-test          35.00   100       100    1.50
arc_ac_qwen2.5-3b_s1                     arc-hard-test            31.50   100       100    0.50
arc_ac_qwen2.5-3b_s1                     arc-very_hard-test       25.00   100       100    1.00
arc_pcl_qwen2.5-3b_s1                    arc-easy-test            51.50   100       100    2.50
arc_pcl_qwen2.5-3b_s1                    arc-medium-test          31.50    90       100    1.50
arc_pcl_qwen2.5-3b_s1                    arc-hard-test            29.50   100       100    0.50
arc_pcl_qwen2.5-3b_s1                    arc-very_hard-test       24.50   100       100    1.00
arc_sec_qwen2.5-3b_s1                    arc-easy-test            50.50    90       100    2.50
arc_sec_qwen2.5-3b_s1                    arc-medium-test          29.00   100       100    1.50
arc_sec_qwen2.5-3b_s1                    arc-hard-test            27.50    90       100    0.50
arc_sec_qwen2.5-3b_s1                    arc-very_hard-test       23.50   100       100    1.00
arc_uniform_qwen2.5-3b_s1                arc-easy-test            57.00   100       100    2.50
arc_uniform_qwen2.5-3b_s1                arc-medium-test          38.00   100       100    1.50
arc_uniform_qwen2.5-3b_s1                arc-hard-test            29.00   100       100    0.50
arc_uniform_qwen2.5-3b_s1                arc-very_hard-test       23.50   100       100    1.00
countdown_ac_qwen2.5-3b_s1               countdown-easy-test      63.00   100       100    2.00
countdown_ac_qwen2.5-3b_s1               countdown-medium-test    34.50    90       100    1.50
countdown_ac_qwen2.5-3b_s1               countdown-hard-test      20.50    90       100    0.00
countdown_ac_qwen2.5-3b_s1               countdown-very_hard-test   15.00    90       100    0.00
countdown_pcl_qwen2.5-3b_s1              countdown-easy-test      62.50   100       100    2.00
countdown_pcl_qwen2.5-3b_s1              countdown-medium-test    33.00    70       100    1.50
countdown_pcl_qwen2.5-3b_s1              countdown-hard-test      19.00    90       100    0.00
countdown_pcl_qwen2.5-3b_s1              countdown-very_hard-test   10.00    90       100    0.00
countdown_sec_qwen2.5-3b_s1              countdown-easy-test      52.50   100       100    2.00
countdown_sec_qwen2.5-3b_s1              countdown-medium-test    26.50   100       100    1.50
countdown_sec_qwen2.5-3b_s1              countdown-hard-test      21.50    90       100    0.00
countdown_sec_qwen2.5-3b_s1              countdown-very_hard-test    8.50   100       100    0.00
countdown_uniform_qwen2.5-3b_s1          countdown-easy-test      75.00   100       100    2.00
countdown_uniform_qwen2.5-3b_s1          countdown-medium-test    40.00   100       100    1.50
countdown_uniform_qwen2.5-3b_s1          countdown-hard-test      22.00   100       100    0.00
countdown_uniform_qwen2.5-3b_s1          countdown-very_hard-test   10.50   100       100    0.00
math_ac_qwen2.5-3b_s1                    test_aime                16.67    90       100    0.00
math_ac_qwen2.5-3b_s1                    test_amc                 38.55    80       100    9.64
math_ac_qwen2.5-3b_s1                    test_math                64.20   100       100   16.80
math_pcl_qwen2.5-3b_s1                   test_aime                 6.67    30       100    0.00
math_pcl_qwen2.5-3b_s1                   test_amc                 37.35   100       100    9.64
math_pcl_qwen2.5-3b_s1                   test_math                65.40   100       100   16.80
math_sec_qwen2.5-3b_s1                   test_aime                10.00    40       100    0.00
math_sec_qwen2.5-3b_s1                   test_amc                 37.35    60       100    9.64
math_sec_qwen2.5-3b_s1                   test_math                64.40    60       100   16.80
math_uniform_qwen2.5-3b_s1               test_aime                10.00    70       100    0.00
math_uniform_qwen2.5-3b_s1               test_amc                 33.73    70       100    9.64
math_uniform_qwen2.5-3b_s1               test_math                64.20   100       100   16.80
zebra_ac_qwen2.5-3b_s1                   zebra-easy-test          68.50   100       100    9.00
zebra_ac_qwen2.5-3b_s1                   zebra-medium-test        48.50   100       100   10.50
zebra_ac_qwen2.5-3b_s1                   zebra-hard-test          38.00    70       100    7.50
zebra_ac_qwen2.5-3b_s1                   zebra-very_hard-test     26.00    90       100    5.00
zebra_pcl_qwen2.5-3b_s1                  zebra-easy-test          67.00   100       100    9.00
zebra_pcl_qwen2.5-3b_s1                  zebra-medium-test        49.50   100       100   10.50
zebra_pcl_qwen2.5-3b_s1                  zebra-hard-test          40.00    60       100    7.50
zebra_pcl_qwen2.5-3b_s1                  zebra-very_hard-test     24.00    60       100    5.00
zebra_sec_qwen2.5-3b_s1                  zebra-easy-test          65.50   100       100    9.00
zebra_sec_qwen2.5-3b_s1                  zebra-medium-test        48.50    60       100   10.50
zebra_sec_qwen2.5-3b_s1                  zebra-hard-test          40.50    90       100    7.50
zebra_sec_qwen2.5-3b_s1                  zebra-very_hard-test     26.50    40       100    5.00
zebra_uniform_qwen2.5-3b_s1              zebra-easy-test          69.00   100       100    9.00
zebra_uniform_qwen2.5-3b_s1              zebra-medium-test        45.00    60       100   10.50
zebra_uniform_qwen2.5-3b_s1              zebra-hard-test          37.50    80       100    7.50
zebra_uniform_qwen2.5-3b_s1              zebra-very_hard-test     29.00   100       100    5.00
```
