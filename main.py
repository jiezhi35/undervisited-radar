#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days.

Method (fitted offline on the 12 public practice snapshots, whose outcomes
are known; the fitted weights are the WEIGHTS constants below):

1. Per game, compute robust level/growth features from the 14 daily counts:
   recent level (mean of last 3 days), 7-day mean/median, OLS and
   visit-weighted log-slopes over 14 and 7 days (the weighting downweights
   noisy low-count days and one-day spikes), last-7d vs prior-7d ratio,
   favorites share, session length, age, and spike/fade indicators
   (last-day vs recent max, max-day share).
2. Two models score each eligible game:
   - a ridge regression of log(30-day gain) on the features, turned into
     P(gain >= 100k - visits) with a normal residual;
   - an unweighted logistic regression of P(breakout) on the same features.
   Games are ranked by the sum of their two rank positions (ensemble).
3. Week kind is estimated from the platform-wide drift (total daily visits
   in the second half of the window vs the first, over all games). When the
   drift is below 1.07 the week looks like a no-breakout week and the
   answer is [] (any pick scores 0 there, an empty list scores 1).
   Otherwise the list length k (1..10) is chosen to maximise the expected
   NDCG-style score, using the summed predicted probabilities as the
   expected number of breakouts.

Stdlib only, deterministic (no randomness, fixed tie-breaks), no network.
"""

import json
import math
import os
import sys

# --- fitted weights (see README for how they were fitted) ---
WEIGHTS = {
    "feature_mean": [4.71223, 4.62482, 4.64775, 0.0162936, 0.0155942, 0.0204094, 0.00167331, -0.0187361, 0.641346, 0.0524672, 13.8987, 3.57277, 11.447, 0.738581, 0.205903, 11.9316, 0.308441, 2.60774, 0.138425],
    "feature_sd": [1.54611, 1.50224, 1.4911, 0.101134, 0.152121, 0.113502, 0.173768, 0.132175, 1.01677, 0.029847, 7.74814, 1.58174, 0.0714767, 0.243095, 0.183199, 4.02776, 0.907775, 1.13824, 0.684764],
    "ridge_coef": [3.56173, -3.22684, 1.18538, 0.544134, -0.698577, 0.062603, 0.0519666, 0.0145608, 0.0658449, 0.0761803, 0.0531895, -0.182422, -0.0120226, 0.16669, 0.0770007, 0.517984, -0.30024, 0.154321, 0.0427021],
    "ridge_intercept": 8.00947,
    "resid_sd": 0.645161,
    "logit_w": [0.274584, 0.198358, 0.591011, 0.412368, -0.174596, -0.0233927, -0.0941911, -0.103743, 0.077325, 0.308172, 0.1698, -0.111276, 0.106475, 0.513405, 0.122862, 0.146826, 0.0192258, 0.439371, 0.190019],
    "logit_b": -4.37019,
}

FEATURES = [
    "log_m3", "log_m7", "log_med7", "ols14", "ols7", "wls14", "wls7",
    "accel", "log_ratio", "fav", "sess", "log_age", "log_need",
    "last_ratio", "maxshare", "nz", "m3_ratio", "ups", "wls_x_level",
]

DRIFT_CUT = 1.07
EXP_K_SCALE = 2.0
W_DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _ols_log(d):
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    if len(nz) < 2:
        return 0.0
    xs = [float(i) for i, _ in nz]
    ys = [math.log(v) for _, v in nz]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    den = sum((x - xm) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def _wls_log(d):
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    if len(nz) < 2:
        return 0.0
    xs = [float(i) for i, _ in nz]
    ys = [math.log(v) for _, v in nz]
    w = [float(v) for _, v in nz]
    sw = sum(w)
    xm = sum(wi * x for wi, x in zip(w, xs)) / sw
    ym = sum(wi * y for wi, y in zip(w, ys)) / sw
    den = sum(wi * (x - xm) ** 2 for wi, x in zip(w, xs))
    if den == 0:
        return 0.0
    return sum(wi * (x - xm) * (y - ym) for wi, x, y in zip(w, xs, ys)) / den


def features(g):
    d = g["daily_visits"]
    n = len(d)
    last7 = d[-7:]
    prior7 = d[-14:-7] if n >= 14 else []
    m7 = sum(last7) / len(last7)
    mp = sum(prior7) / len(prior7) if prior7 else 0.0
    nz_vals = [v for v in last7 if v > 0]
    med7 = _median(nz_vals) if nz_vals else 0.0
    ratio = m7 / mp if mp > 0 else (10.0 if m7 > 0 else 0.0)
    m3 = sum(d[-3:]) / 3.0
    m3p = sum(d[-6:-3]) / 3.0 if n >= 6 else m3
    lo = max(1, n - 6)
    ups = sum(1 for i in range(lo, n) if d[i] > d[i - 1])
    w14 = _wls_log(d)
    w7 = _wls_log(d[-7:])
    o14 = _ols_log(d)
    fav = g["favorites"] / max(1, g["visits"])
    return {
        "log_m3": math.log(m3 + 1),
        "log_m7": math.log(m7 + 1),
        "log_med7": math.log(med7 + 1),
        "ols14": o14,
        "ols7": _ols_log(d[-7:]),
        "wls14": w14,
        "wls7": w7,
        "accel": w7 - w14,
        "log_ratio": math.log(ratio),
        "fav": fav,
        "sess": float(g["avg_session_min"]),
        "log_age": math.log(g["days_since_release"]),
        "log_need": math.log(100000 - g["visits"]),
        "last_ratio": d[-1] / max(last7) if max(last7) else 0.0,
        "maxshare": max(d) / max(1, sum(d)),
        "nz": float(sum(1 for v in d if v > 0)),
        "m3_ratio": math.log((m3 / m3p) if m3p > 0 else (10.0 if m3 > 0 else 1.0)),
        "ups": float(ups),
        "wls_x_level": w14 * math.log(m3 + 1),
    }


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _ranks(vals):
    """Ascending ranks 0..n-1; ties broken by list order (stable)."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    for r, i in enumerate(order):
        ranks[i] = float(r)
    return ranks


def rank_games(snap):
    games = snap["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    # platform drift: second half vs first half of the window, all games
    first = 0
    second = 0
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        first += sum(d[:h])
        second += sum(d[h:])
    drift = (second / first) if first > 0 else (2.0 if second > 0 else 1.0)
    if drift < DRIFT_CUT:
        return []

    w = WEIGHTS
    mu = w["feature_mean"]
    sd = w["feature_sd"]
    rc = w["ridge_coef"]
    lw = w["logit_w"]
    p_gain = []
    p_br = []
    for g in elig:
        f = features(g)
        x = [(f[name] - mu[i]) / sd[i] for i, name in enumerate(FEATURES)]
        pred = w["ridge_intercept"] + sum(c * xi for c, xi in zip(rc, x))
        p_gain.append(_norm_cdf((pred - f["log_need"]) / w["resid_sd"]))
        z = w["logit_b"] + sum(c * xi for c, xi in zip(lw, x))
        z = max(-30.0, min(30.0, z))
        p_br.append(1.0 / (1.0 + math.exp(-z)))
    combined = [a + b for a, b in zip(_ranks(p_gain), _ranks(p_br))]
    order = sorted(range(len(elig)),
                   key=lambda i: (-combined[i], -p_gain[i], elig[i]["id"]))
    ranked_p = [p_gain[i] for i in order]
    # choose list length maximising expected NDCG-style score
    est_br = min(10.0, max(0.0, sum(p_gain) * EXP_K_SCALE))
    best_k = 0
    best_e = 0.0
    for k in range(1, min(10, len(order)) + 1):
        n = max(k, int(round(est_br)))
        ideal = sum(W_DISCOUNT[:n])
        egain = sum(ranked_p[i] * W_DISCOUNT[i] for i in range(k))
        e = egain / ideal if ideal > 0 else 0.0
        if e > best_e:
            best_e = e
            best_k = k
    return [elig[i]["id"] for i in order[:best_k]]


def find_input(input_dir):
    names = sorted(fn for fn in os.listdir(input_dir) if fn.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in " + input_dir)
    return os.path.join(input_dir, names[0])


def main(argv):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        in_path = argv[1]
        case_id = os.path.basename(in_path)
        if case_id.endswith(".in"):
            case_id = case_id[:-3]
        out_path = os.path.join(output_dir, case_id + ".out")
    else:
        in_path = find_input(input_dir)
        case_id = os.path.basename(in_path)[:-3]
        out_path = os.path.join(output_dir, case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_games(snap)
    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
