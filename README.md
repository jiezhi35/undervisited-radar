# Undervisited Radar

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"** — a program that reads one snapshot of Roblox game records and
ranks the games under 25,000 visits most likely to pass 100,000 visits
within the following 30 days.

## Run

The grader runs `python3 main.py` (Python 3.13, stdlib only, no network).
The program finds the single `<id>.in` file in `/input` and writes
`/output/<id>.out` as `{"ranked": [...]}` (at most 10 ids, or `[]`).

Locally:

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

## Method

Fitted offline on the 12 public practice snapshots (whose outcomes are
known) and validated with the kit's reference checker.

1. **Features.** Per game, robust level/growth features from the 14 daily
   counts: recent level (mean of the last 3 days), 7-day mean and median,
   OLS and visit-weighted log-slopes over 14 and 7 days (the weighting
   downweights noisy low-count days and one-day spikes), last-7d vs
   prior-7d ratio, favorites share, session length, age, and spike/fade
   indicators (last day vs recent max, max-day share).
2. **Ensemble ranker.** Two models score each eligible game:
   - a ridge regression of log 30-day gain on the features, converted to
     P(gain ≥ 100,000 − visits) with a normal residual;
   - an unweighted logistic regression of P(breakout) on the same
     features.
   Games are ranked by the sum of their two rank positions. The fitted
   weights are the `WEIGHTS` constants in `main.py` (ridge λ=0.3,
   log-gain R²≈0.86 on the practice set).
3. **Week gate.** The platform-wide drift (total daily visits in the
   second half of the window vs the first, over all games) estimates the
   week kind. Below 1.07 the week looks like a no-breakout week and the
   answer is `[]` — any pick scores 0 there, an empty list scores 1.
   Otherwise the list length k (1–10) is chosen to maximise the expected
   NDCG-style score, using the summed predicted probabilities (×2) as
   the expected number of breakouts.

## Local validation (kit reference checker, bar 0.4)

| case | score | | case | score |
| ---- | ----- | | ---- | ----- |
| ex1  | 1.00  | | p07  | 0.63  |
| p01  | 0.17  | | p08  | 0.93  |
| p02  | 0.34  | | p09  | 0.57  |
| p03  | 0.55  | | p10  | 1.00  |
| p04  | 0.64  | | p11  | 1.00  |
| p05  | 0.43  | | p12  | 1.00  |
| p06  | 0.64  | |      |       |

10 of 12 practice snapshots pass at bar 0.4 (plus ex1 at 1.0). The two
misses are quiet weeks whose breakouts include games that were flat or
falling at the snapshot (unpredictable by the rules). Outputs are
byte-identical across repeated runs, and each case runs in ~0.1 s
(cap 2 s).

## License

MIT — see `LICENSE`.
