#!/usr/bin/env python3
"""Vibration trend classification entry for make.fun."""

import bisect
import json
import math
import os
import statistics
from pathlib import Path

MIN_LOG_CHANGE = 0.165  # ~1.18x multiplicative shift


def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    """Compute exact weighted quantile q in [0, 1]."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    pairs = sorted(zip(values, weights))
    tot = sum(w for _, w in pairs)
    if tot <= 0.0:
        return pairs[len(pairs) // 2][0]
    target = q * tot
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= target:
            return v
    return pairs[-1][0]


def med3(a: float, b: float, c: float) -> float:
    """Fast median of 3 floats."""
    if a <= b:
        if b <= c:
            return b
        return c if a <= c else a
    if a <= c:
        return a
    return c if b <= c else b


def rolling_median(y: list[float], half_win: int = 2) -> list[float]:
    """Compute rolling median with window 2*half_win + 1."""
    n = len(y)
    out = [0.0] * n
    if half_win == 1 and n >= 3:
        out[0] = 0.5 * (y[0] + y[1])
        for i in range(1, n - 1):
            out[i] = med3(y[i - 1], y[i], y[i + 1])
        out[n - 1] = 0.5 * (y[n - 2] + y[n - 1])
        return out
    for i in range(n):
        lo = 0 if i < half_win else i - half_win
        hi = n if i + half_win + 1 > n else i + half_win + 1
        win = sorted(y[lo:hi])
        m = len(win)
        out[i] = win[m // 2] if (m & 1) else 0.5 * (win[m // 2 - 1] + win[m // 2])
    return out


def compute_mad(vals: list[float], center: float | None = None) -> float:
    if not vals:
        return 0.0
    med = statistics.median(vals) if center is None else center
    devs = [abs(v - med) for v in vals]
    return 1.4826 * statistics.median(devs)


def solve_sym_3x3(
    a00: float,
    a01: float,
    a02: float,
    a11: float,
    a12: float,
    a22: float,
    b0: float,
    b1: float,
    b2: float,
) -> tuple[float, float, float] | None:
    """Closed-form symmetric 3x3 solver via cofactors (no allocations)."""
    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-12:
        return None
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv = 1.0 / det
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv
    return (x0, x1, x2)


def spearman_corr(ys: list[float]) -> float:
    """Compute Spearman rank correlation between 0..n-1 and ys."""
    n = len(ys)
    if n < 3:
        return 0.0
    # Subsample evenly if very long for speed
    if n > 500:
        step = n / 500.0
        ys = [ys[int(i * step)] for i in range(500)]
        n = 500
    order = sorted(range(n), key=ys.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v_i = ys[order[i]]
        while j + 1 < n and ys[order[j + 1]] == v_i:
            j += 1
        avg_r = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    mx = 0.5 * (n - 1)
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for idx in range(n):
        dx = idx - mx
        dy = ranks[idx] - mx
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    denom = math.sqrt(dx2 * dy2)
    return num / denom if denom > 1e-12 else 0.0


def extract_active_series(
    ts: list[float], vs: list[float]
) -> tuple[list[float], list[float], list[bool], list[bool]]:
    """Separate inactive floor runs from active readings and mark sensor glitches.

    Returns (active_ts, active_logv, is_glitch, after_inactive).
    """
    n = len(vs)
    logv = [math.log(v) for v in vs]
    slog = sorted(logv)

    candidates: list[tuple[float, float]] = []

    # Path A: top adjacent log-gaps
    gap_list: list[tuple[float, int]] = []
    min_gap = math.log(1.45)
    for i in range(n - 1):
        g = slog[i + 1] - slog[i]
        if g >= min_gap and (n - (i + 1)) >= 3:
            gap_list.append((g, i))
    gap_list.sort(reverse=True)
    for g, i in gap_list[:8]:
        candidates.append((0.5 * (slog[i] + slog[i + 1]), g))

    # Path B: bimodal valley detector for large n with spin-up bridge points
    if n >= 40 and (slog[-1] - slog[0]) >= math.log(3.2):
        nb = 60
        lo_v, hi_v = slog[0], slog[-1]
        span_v = hi_v - lo_v
        counts = [0] * nb
        inv_bw = (nb - 1) / span_v
        for x in slog:
            b = int((x - lo_v) * inv_bw)
            if b >= nb:
                b = nb - 1
            counts[b] += 1
        sm = [0.0] * nb
        for b in range(nb):
            c0 = counts[b - 1] if b > 0 else counts[b]
            c2 = counts[b + 1] if b + 1 < nb else counts[b]
            sm[b] = 0.25 * c0 + 0.5 * counts[b] + 0.25 * c2
        peaks = [
            b
            for b in range(nb)
            if (b == 0 or sm[b] >= sm[b - 1])
            and (b == nb - 1 or sm[b] >= sm[b + 1])
            and sm[b] >= max(2.0, 0.02 * n)
        ]
        if len(peaks) >= 2:
            bw = span_v / (nb - 1)
            for p1_idx in range(len(peaks)):
                p1 = peaks[p1_idx]
                for p2_idx in range(p1_idx + 1, len(peaks)):
                    p2 = peaks[p2_idx]
                    if (p2 - p1) * bw < math.log(3.0):
                        continue
                    v_bin = min(range(p1 + 1, p2), key=sm.__getitem__)
                    if sm[v_bin] <= 0.05 * min(sm[p1], sm[p2]):
                        thr_b = lo_v + v_bin * bw
                        pos = bisect.bisect_left(slog, thr_b)
                        if pos >= 3 and (n - pos) >= 3:
                            lo95 = slog[min(pos - 1, int(0.95 * pos))]
                            hi05 = slog[min(n - 1, pos + int(0.05 * (n - pos)))]
                            gap_eff = max(0.0, hi05 - lo95)
                            candidates.append((thr_b, gap_eff))

    best_split = None
    best_score = 0.0

    for thr, gap_eff in candidates:
        pos = bisect.bisect_left(slog, thr)
        cnt_lo = pos
        cnt_hi = n - cnt_lo
        if cnt_lo < 1 or cnt_hi < 3:
            continue
        med_lo = slog[cnt_lo // 2]
        med_hi = slog[cnt_lo + cnt_hi // 2]
        med_diff = med_hi - med_lo

        runs: list[tuple[bool, int, int]] = []
        k = 0
        while k < n:
            cur = logv[k] < thr
            j = k + 1
            while j < n and (logv[j] < thr) == cur:
                j += 1
            runs.append((cur, k, j))
            k = j

        valid = False
        n_runs = len(runs)
        if n_runs == 2 and runs[0][0]:
            if med_diff >= math.log(7.0) and gap_eff >= math.log(3.5):
                valid = True
        elif n_runs == 2 and not runs[0][0]:
            if med_diff >= math.log(2.8) and gap_eff >= math.log(1.8):
                valid = True
        elif n_runs == 3 and runs[0][0] and runs[2][0]:
            if med_diff >= math.log(8.0) and gap_eff >= math.log(4.5):
                valid = True
        elif n_runs == 3 and not runs[0][0] and not runs[2][0]:
            if med_diff >= math.log(2.8) and gap_eff >= math.log(1.8):
                valid = True
            elif cnt_lo <= 2 and med_diff >= math.log(2.5):
                valid = True
        elif n_runs >= 4:
            if med_diff >= math.log(3.2) and gap_eff >= math.log(1.45):
                valid = True

        if valid:
            score = gap_eff + 0.5 * med_diff
            if score > best_score:
                best_score = score
                best_split = runs

    active_ts: list[float] = []
    active_logv: list[float] = []
    is_glitch: list[bool] = []
    after_inactive: list[bool] = []

    if best_split is None:
        active_ts = list(ts)
        active_logv = list(logv)
        is_glitch = [False] * n
        after_inactive = [False] * n
    else:
        just_had_inactive = False
        for is_lo, s, e in best_split:
            rlen = e - s
            if is_lo:
                if rlen >= 3 or s == 0 or e == n:
                    just_had_inactive = True
                    continue
                for idx in range(s, e):
                    active_ts.append(ts[idx])
                    active_logv.append(logv[idx])
                    is_glitch.append(True)
                    after_inactive.append(False)
            else:
                for idx in range(s, e):
                    active_ts.append(ts[idx])
                    active_logv.append(logv[idx])
                    is_glitch.append(False)
                    after_inactive.append(just_had_inactive and idx == s)
                just_had_inactive = False

    # Mark large sampling gaps as potential restart points
    n_act = len(active_ts)
    if n_act >= 4:
        dts = [active_ts[i + 1] - active_ts[i] for i in range(n_act - 1)]
        pos_dts = [d for d in dts if d > 1e-6]
        med_dt = statistics.median(pos_dts) if pos_dts else 1.0
        gap_restart_thr = max(5.0, 5.0 * med_dt)
        for i in range(1, n_act):
            if active_ts[i] - active_ts[i - 1] >= gap_restart_thr:
                after_inactive[i] = True

    # Detect isolated non-floor sensor glitches (fast inline 3-neighbor medians)
    ng_idx = [i for i, g in enumerate(is_glitch) if not g]
    m = len(ng_idx)
    if m >= 7:
        ng_y = [active_logv[i] for i in ng_idx]
        diffs = [abs(ng_y[i + 1] - ng_y[i]) for i in range(m - 1)]
        mad_diff = 1.4826 * statistics.median(diffs) if diffs else 0.05
        thr_gl = max(0.50, 5.5 * mad_diff)

        for j in range(1, m - 1):
            if j >= 3:
                l_med = med3(ng_y[j - 3], ng_y[j - 2], ng_y[j - 1])
            elif j == 2:
                l_med = 0.5 * (ng_y[0] + ng_y[1])
            else:
                l_med = ng_y[0]
            if j + 3 < m:
                r_med = med3(ng_y[j + 1], ng_y[j + 2], ng_y[j + 3])
            elif j + 2 < m:
                r_med = 0.5 * (ng_y[j + 1] + ng_y[j + 2])
            else:
                r_med = ng_y[m - 1]
            yj = ng_y[j]
            dl = yj - l_med
            dr = yj - r_med
            dl1 = yj - ng_y[j - 1]
            dr1 = yj - ng_y[j + 1]
            if (
                dl * dr > 0.0
                and dl1 * dr1 > 0.0
                and dl * dl1 > 0.0
                and (abs(dl) if abs(dl) < abs(dr) else abs(dr)) > thr_gl
                and (abs(dl1) if abs(dl1) < abs(dr1) else abs(dr1)) > 0.65 * thr_gl
            ):
                is_glitch[ng_idx[j]] = True

        # Interior 2-pt sharp low drops (e.g., spin-up readings)
        for j in range(1, m - 2):
            if is_glitch[ng_idx[j]] and is_glitch[ng_idx[j + 1]]:
                continue
            if j >= 3:
                l_med = med3(ng_y[j - 3], ng_y[j - 2], ng_y[j - 1])
            elif j == 2:
                l_med = 0.5 * (ng_y[0] + ng_y[1])
            else:
                l_med = ng_y[0]
            if j + 4 < m:
                r_med = med3(ng_y[j + 2], ng_y[j + 3], ng_y[j + 4])
            elif j + 3 < m:
                r_med = 0.5 * (ng_y[j + 2] + ng_y[j + 3])
            else:
                r_med = ng_y[m - 1]
            if (
                ng_y[j] - l_med < -thr_gl
                and ng_y[j] - r_med < -thr_gl
                and ng_y[j + 1] - l_med < -thr_gl
                and ng_y[j + 1] - r_med < -thr_gl
            ):
                is_glitch[ng_idx[j]] = True
                is_glitch[ng_idx[j + 1]] = True

        # Extreme lone boundary glitch at first or last active reading
        thr_edge = max(0.75, 7.0 * mad_diff)
        if abs(ng_y[0] - med3(ng_y[1], ng_y[2], ng_y[3])) > thr_edge:
            is_glitch[ng_idx[0]] = True
        if abs(ng_y[-1] - med3(ng_y[-4], ng_y[-3], ng_y[-2])) > thr_edge:
            is_glitch[ng_idx[-1]] = True

    return active_ts, active_logv, is_glitch, after_inactive


def compute_time_weights(ct: list[float]) -> list[float]:
    """Assign each reading a bounded time-support weight to neutralize sampling bursts."""
    m = len(ct)
    if m == 1:
        return [1.0]
    dts = [ct[i + 1] - ct[i] for i in range(m - 1)]
    pos_dts = [d for d in dts if d > 1e-6]
    med_dt = statistics.median(pos_dts) if pos_dts else 1.0
    cap = min(max(2.0 * med_dt, 1.5), 4.0)
    w = [0.0] * m
    for i in range(m):
        dl = min(ct[i] - ct[i - 1], cap) if i > 0 else min(dts[0], cap)
        dr = min(ct[i + 1] - ct[i], cap) if i < m - 1 else min(dts[-1], cap)
        v = 0.5 * (dl + dr)
        w[i] = v if v > 0.02 else 0.02
    return w


def build_prefix_sums(
    ct: list[float], cy: list[float], w: list[float]
) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    m = len(ct)
    W = [0.0] * (m + 1)
    Wy = [0.0] * (m + 1)
    Wy2 = [0.0] * (m + 1)
    Wt = [0.0] * (m + 1)
    Wt2 = [0.0] * (m + 1)
    Wty = [0.0] * (m + 1)
    sw = swy = swy2 = swt = swt2 = swty = 0.0
    for i in range(m):
        wi = w[i]
        yi = cy[i]
        ti = ct[i]
        wy = wi * yi
        wt = wi * ti
        sw += wi
        swy += wy
        swy2 += wy * yi
        swt += wt
        swt2 += wt * ti
        swty += wt * yi
        W[i + 1] = sw
        Wy[i + 1] = swy
        Wy2[i + 1] = swy2
        Wt[i + 1] = swt
        Wt2[i + 1] = swt2
        Wty[i + 1] = swty
    return W, Wy, Wy2, Wt, Wt2, Wty


def build_candidate_grid(ct: list[float], max_pts: int = 110) -> list[int]:
    """Build a sorted grid of candidate indices combining index-uniform and time-uniform sampling."""
    m = len(ct)
    if m <= max_pts:
        return list(range(1, m))
    idx_set: set[int] = set()
    half = max_pts // 2
    for j in range(half):
        idx = 1 + int(j * (m - 2) / max(1, half - 1))
        idx_set.add(idx)
    t0, t1 = ct[0], ct[-1]
    span = t1 - t0
    if span > 0:
        for j in range(half):
            target = t0 + span * j / max(1, half - 1)
            pos = bisect.bisect_left(ct, target)
            if 1 <= pos < m:
                idx_set.add(pos)
    return sorted(idx_set)


def detect_unconfirmed_tail(
    active_ts: list[float],
    c_map: list[int],
    ct: list[float],
    cy: list[float],
    w: list[float],
    clean_after_inact: list[bool],
) -> int | None:
    """Detect a clear upward tail departure at the very end that triggers Rule C or ambiguous zone.

    Returns the clean start index `s` of the tail if detected, else None.
    """
    m = len(ct)
    if m < 8:
        return None

    t_last = active_ts[-1]
    n_act = len(active_ts)

    # Estimate baseline from first 75% of clean readings (robust to tail)
    base_end = max(6, int(0.75 * m))
    y_init = cy[:base_end]
    w_init = w[:base_end]
    base_med = weighted_quantile(y_init, w_init, 0.50)
    base_q90 = weighted_quantile(y_init, w_init, 0.90)
    base_mad = compute_mad(y_init, base_med)
    elev_thr = max(base_med + max(0.18, 2.4 * base_mad), base_q90 + 0.03)

    # Walk backwards from the end to find maximal contiguous elevated tail
    s = m
    while s > 6 and cy[s - 1] >= elev_thr:
        s -= 1

    k_tail = m - s
    if k_tail < 2:
        return None

    pre_y = cy[:s]
    pre_w = w[:s]
    pre_med = weighted_quantile(pre_y, pre_w, 0.50)
    pre_q90 = weighted_quantile(pre_y, pre_w, 0.90)
    pre_mad = compute_mad(pre_y, pre_med)

    tail_y = cy[s:]
    tail_med = statistics.median(tail_y)
    tail_min = min(tail_y)

    if tail_med - pre_med < max(0.21, 3.0 * pre_mad):
        return None
    if tail_min - pre_med < max(0.15, 1.8 * pre_mad):
        return None
    if tail_med < pre_q90 + 0.04:
        return None

    # Exclude return to an earlier high regime
    high_lvl = tail_med - 0.08
    pre_sm = rolling_median(pre_y, 1)
    tot_pre_w = sum(pre_w)
    high_w = sum(wi for yi, wi in zip(pre_sm, pre_w) if yi >= high_lvl)
    if tot_pre_w > 0 and (high_w / tot_pre_w) >= 0.10:
        return None
    run = 0
    for yi in pre_y:
        if yi >= high_lvl:
            run += 1
            if run >= 3:
                return None
        else:
            run = 0

    ai_first = c_map[s]
    if ai_first <= 0:
        return None

    # Exclude restart transient right after inactive period / large gap
    if clean_after_inact[s]:
        if tail_y[-1] < tail_y[0] - 0.06 or (
            k_tail >= 3 and tail_y[-1] < max(tail_y[:-1]) - 0.10
        ):
            return None

    # Exact Rule C time calculation using FULL active_ts (before removing glitches)
    t_first_elev = active_ts[ai_first]
    t_last_pre = active_ts[ai_first - 1]
    mid = 0.5 * (t_last_pre + t_first_elev)
    tail_span = t_last - mid
    post_act_cnt = n_act - ai_first
    post_span = t_last - t_first_elev

    # Rule C: 2..5 elevated non-glitch readings AND (t_last - mid) < 7 days
    if 2 <= k_tail <= 5 and tail_span < 7.0:
        return s

    # Ambiguous zone between Rule C and confirmation:
    # 6 post-onset readings, OR span in [7, 14) days, OR >=6 readings with span < 14 days
    if post_act_cnt == 6 or k_tail == 6:
        return s
    if 7.0 <= tail_span < 14.0 or post_span < 14.0:
        return s

    return None


def classify_series(ts: list[float], vs: list[float]) -> dict[str, object]:
    """Classify a single vibration time series."""
    t_min, t_max = ts[0], ts[-1]

    active_ts, active_logv, is_glitch, after_inactive = extract_active_series(ts, vs)
    n_act = len(active_ts)

    # Rule A & Rule B (strictly first, takes precedence over any shape)
    if n_act < 15 or (active_ts[-1] - active_ts[0]) < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    c_map = [i for i, g in enumerate(is_glitch) if not g]
    m = len(c_map)
    if m < 8:
        return {"label": "insufficient_data", "onset_time": None}

    ct = [active_ts[i] for i in c_map]
    cy = [active_logv[i] for i in c_map]
    w = compute_time_weights(ct)

    # Propagate after_inactive across any intervening glitches onto clean indices
    clean_after_inact = [False] * m
    for ci in range(1, m):
        prev_a = c_map[ci - 1]
        cur_a = c_map[ci]
        for a in range(prev_a + 1, cur_a + 1):
            if after_inactive[a]:
                clean_after_inact[ci] = True
                break

    # Precompute bracket midpoints for all clean indices
    mid_t = [
        0.5 * (active_ts[c_map[i] - 1] + active_ts[c_map[i]])
        if c_map[i] > 0
        else active_ts[0]
        for i in range(m)
    ]

    # Light Winsorization against 5-point rolling median for WLS search robustness
    ymed5 = rolling_median(cy, 2)
    dev_mad = compute_mad([cy[i] - ymed5[i] for i in range(m)], 0.0)
    clip_thr = max(0.35, 4.0 * dev_mad)
    cy_rob = [
        ymed5[i] + max(-clip_thr, min(clip_thr, cy[i] - ymed5[i])) for i in range(m)
    ]

    # Normalized linear values (scale-invariant, overflow-safe)
    base_shift = statistics.median(cy_rob)
    cy_lin = [math.exp(max(-15.0, min(15.0, y - base_shift))) for y in cy_rob]

    # Build prefix sums for log and linear spaces
    W, Wy, Wy2, Wt, Wt2, Wty = build_prefix_sums(ct, cy_rob, w)
    _, Ly, Ly2, _, _, Lty = build_prefix_sums(ct, cy_lin, w)

    totW = W[m]
    totWy = Wy[m]
    totWy2 = Wy2[m]
    sse0 = max(0.0, totWy2 - totWy * totWy / totW)
    mean0 = totWy / totW

    totLy = Ly[m]
    totLy2 = Ly2[m]
    sse0_lin = max(0.0, totLy2 - totLy * totLy / totW)

    # Confirmation bounds on clean index ci -> active index ai = c_map[ci]
    t_first = active_ts[0]
    t_last = active_ts[-1]
    confirmed = [False] * m
    for ci in range(1, m):
        ai = c_map[ci]
        if (
            ai >= 6
            and (n_act - ai) >= 7
            and (active_ts[ai - 1] - t_first) >= 10.0
            and (t_last - active_ts[ai]) >= 14.0
        ):
            confirmed[ci] = True

    conf_indices = [ci for ci in range(1, m) if confirmed[ci]]
    cy_sm3 = rolling_median(cy, 1)

    # Check if there is an unconfirmed late tail (Rule C / ambiguous zone)
    unconf_tail_s = detect_unconfirmed_tail(
        active_ts, c_map, ct, cy, w, clean_after_inact
    )

    # ---- Model 1: Step (flat -> flat, upward) in log space, O(m) ----
    best_step = (sse0, -1, mean0, mean0)
    for k in conf_indices:
        w1 = W[k]
        w2 = totW - w1
        if w1 <= 0.0 or w2 <= 0.0:
            continue
        wy1 = Wy[k]
        wy2 = totWy - wy1
        m1 = wy1 / w1
        m2 = wy2 / w2
        if m2 <= m1:
            continue
        sse = totWy2 - (wy1 * m1 + wy2 * m2)
        if sse < 0.0:
            sse = 0.0
        if sse < best_step[0]:
            best_step = (sse, k, m1, m2)

    # ---- Model 2a: Hinge (flat -> linear rise) in log space, O(m) ----
    best_hinge_log = (sse0, -1, mean0, 0.0)
    wt_m = Wt[m]
    wt2_m = Wt2[m]
    wty_m = Wty[m]
    lty_m = Lty[m]
    for k in conf_indices:
        if k >= m - 1:
            continue
        t0 = mid_t[k]
        w2 = totW - W[k]
        wt2 = wt_m - Wt[k]
        wt2_2 = wt2_m - Wt2[k]
        wy2 = totWy - Wy[k]
        wty2 = wty_m - Wty[k]
        sd = wt2 - t0 * w2
        sdd = wt2_2 - 2.0 * t0 * wt2 + t0 * t0 * w2
        sdy = wty2 - t0 * wy2
        det = totW * sdd - sd * sd
        if det <= 1e-12:
            continue
        b = (totW * sdy - sd * totWy) / det
        if b <= 0.0:
            continue
        a = (totWy - b * sd) / totW
        sse = totWy2 - a * totWy - b * sdy
        if sse < 0.0:
            sse = 0.0
        if sse < best_hinge_log[0]:
            best_hinge_log = (sse, k, a, b)

    # ---- Model 2b: Hinge (flat -> linear rise) in linear space, O(m) ----
    best_hinge_lin = (sse0_lin, -1, totLy / totW, 0.0)
    for k in conf_indices:
        if k >= m - 1:
            continue
        t0 = mid_t[k]
        w2 = totW - W[k]
        wt2 = wt_m - Wt[k]
        wt2_2 = wt2_m - Wt2[k]
        ly2 = totLy - Ly[k]
        lty2 = lty_m - Lty[k]
        sd = wt2 - t0 * w2
        sdd = wt2_2 - 2.0 * t0 * wt2 + t0 * t0 * w2
        sdy = lty2 - t0 * ly2
        det = totW * sdd - sd * sd
        if det <= 1e-12:
            continue
        b = (totW * sdy - sd * totLy) / det
        if b <= 0.0:
            continue
        a = (totLy - b * sd) / totW
        sse = totLy2 - a * totLy - b * sdy
        if sse < 0.0:
            sse = 0.0
        if sse < best_hinge_lin[0]:
            best_hinge_lin = (sse, k, a, b)

    # Coarse grid for 2-breakpoint models + 2-pass coordinate descent local refinement
    grid = build_candidate_grid(ct, max_pts=110)
    grid_conf = [g for g in grid if confirmed[g]]
    grid_step = max(1, m // 100)
    ct_end = ct[-1]

    # ---- Model 3: Ramp-plateau (flat -> ramp [t0, t1] -> persistent flat plateau) ----
    def eval_ramp(k1: int, k2: int, use_lin: bool) -> tuple[float, float, float] | None:
        t0 = mid_t[k1]
        t1 = ct[k2]
        post_span = ct_end - t0
        req = 0.25 * post_span
        if req < 7.0:
            req = 7.0
        if (ct_end - t1) < req:
            return None
        dt = t1 - t0
        if dt <= 1e-6:
            return None
        wm = W[k2] - W[k1]
        wr = totW - W[k2]
        wtm = Wt[k2] - Wt[k1]
        wt2m = Wt2[k2] - Wt2[k1]
        inv = 1.0 / dt
        su = (wtm - t0 * wm) * inv + wr
        suu = (wt2m - 2.0 * t0 * wtm + t0 * t0 * wm) * inv * inv + wr
        det = totW * suu - su * su
        if det <= 1e-12:
            return None
        if use_lin:
            ym = Ly[k2] - Ly[k1]
            tym = Lty[k2] - Lty[k1]
            yr = totLy - Ly[k2]
            suy = (tym - t0 * ym) * inv + yr
            d = (totW * suy - su * totLy) / det
            if d <= 0.0:
                return None
            a = (totLy - d * su) / totW
            sse = totLy2 - a * totLy - d * suy
        else:
            ym = Wy[k2] - Wy[k1]
            tym = Wty[k2] - Wty[k1]
            yr = totWy - Wy[k2]
            suy = (tym - t0 * ym) * inv + yr
            d = (totW * suy - su * totWy) / det
            if d <= 0.0:
                return None
            a = (totWy - d * su) / totW
            sse = totWy2 - a * totWy - d * suy
        return (0.0 if sse < 0.0 else sse, a, a + d)

    best_ramp_log = (sse0, -1, -1, mean0, mean0)
    best_ramp_lin = (sse0_lin, -1, -1, totLy / totW, totLy / totW)
    for k1 in grid_conf:
        for k2 in grid:
            if k2 <= k1 or k2 > m - 4:
                continue
            r_log = eval_ramp(k1, k2, False)
            if r_log is not None and r_log[0] < best_ramp_log[0]:
                best_ramp_log = (r_log[0], k1, k2, r_log[1], r_log[2])
            r_lin = eval_ramp(k1, k2, True)
            if r_lin is not None and r_lin[0] < best_ramp_lin[0]:
                best_ramp_lin = (r_lin[0], k1, k2, r_lin[1], r_lin[2])

    if grid_step > 1:
        for is_lin in (False, True):
            cur = best_ramp_lin if is_lin else best_ramp_log
            if cur[1] < 0:
                continue
            rad = grid_step + 2
            for _ in range(2):
                c1, c2 = cur[1], cur[2]
                for k1 in range(max(1, c1 - rad), min(c2, c1 + rad + 1)):
                    if not confirmed[k1]:
                        continue
                    res = eval_ramp(k1, c2, is_lin)
                    if res is not None and res[0] < cur[0]:
                        cur = (res[0], k1, c2, res[1], res[2])
                c1, c2 = cur[1], cur[2]
                for k2 in range(max(c1 + 1, c2 - rad), min(m - 3, c2 + rad + 1)):
                    res = eval_ramp(c1, k2, is_lin)
                    if res is not None and res[0] < cur[0]:
                        cur = (res[0], c1, k2, res[1], res[2])
            if is_lin:
                best_ramp_lin = cur
            else:
                best_ramp_log = cur

    # ---- Model 4: 2-stage sustained rise (flat -> s1 > 0 -> s2 > 0) in log space ----
    def eval_2stage(k1: int, k2: int) -> tuple[float, float, float, float] | None:
        t0 = mid_t[k1]
        t1 = ct[k2]
        if (t1 - t0) < 3.0 or (ct_end - t1) < 7.0:
            return None
        dt = t1 - t0
        wm = W[k2] - W[k1]
        wr = totW - W[k2]
        wtm = Wt[k2] - Wt[k1]
        wt2m = Wt2[k2] - Wt2[k1]
        wtr = wt_m - Wt[k2]
        wt2r = wt2_m - Wt2[k2]
        wym = Wy[k2] - Wy[k1]
        wtym = Wty[k2] - Wty[k1]
        wyr = totWy - Wy[k2]
        wtyr = wty_m - Wty[k2]

        s1 = (wtm - t0 * wm) + dt * wr
        s11 = (wt2m - 2.0 * t0 * wtm + t0 * t0 * wm) + dt * dt * wr
        s1y = (wtym - t0 * wym) + dt * wyr
        s2 = wtr - t1 * wr
        s22 = wt2r - 2.0 * t1 * wtr + t1 * t1 * wr
        s2y = wtyr - t1 * wyr
        s12 = dt * s2

        sol = solve_sym_3x3(totW, s1, s2, s11, s12, s22, totWy, s1y, s2y)
        if sol is None:
            return None
        a, b1, b2 = sol
        if b1 <= 0.0 or b2 <= 0.0:
            return None
        sse = totWy2 - a * totWy - b1 * s1y - b2 * s2y
        return (0.0 if sse < 0.0 else sse, a, b1, b2)

    best_2stage = (sse0, -1, -1, mean0, 0.0, 0.0)
    for k1 in grid_conf:
        for k2 in grid:
            if k2 <= k1 + 1 or k2 > m - 4:
                continue
            r2s = eval_2stage(k1, k2)
            if r2s is not None and r2s[0] < best_2stage[0]:
                best_2stage = (r2s[0], k1, k2, r2s[1], r2s[2], r2s[3])

    if grid_step > 1 and best_2stage[1] >= 0:
        rad = grid_step + 2
        for _ in range(2):
            c1, c2 = best_2stage[1], best_2stage[2]
            for k1 in range(max(1, c1 - rad), min(c2 - 1, c1 + rad + 1)):
                if not confirmed[k1]:
                    continue
                r2s = eval_2stage(k1, c2)
                if r2s is not None and r2s[0] < best_2stage[0]:
                    best_2stage = (r2s[0], k1, c2, r2s[1], r2s[2], r2s[3])
            c1, c2 = best_2stage[1], best_2stage[2]
            for k2 in range(max(c1 + 2, c2 - rad), min(m - 3, c2 + rad + 1)):
                r2s = eval_2stage(c1, k2)
                if r2s is not None and r2s[0] < best_2stage[0]:
                    best_2stage = (r2s[0], c1, k2, r2s[1], r2s[2], r2s[3])

    # ---- Model 5: Spike-recovery (b0 -> p -> b2) in log space ----
    def eval_spike(k1: int, k2: int) -> tuple[float, float, float, float] | None:
        if k2 < k1 + 3 or k2 > m - 3:
            return None
        sp_dur = ct[k2 - 1] - ct[k1]
        sp_brack = ct[k2] - ct[k1 - 1]
        if sp_dur < 1.0 or sp_brack < 2.0:
            return None
        w1 = W[k1]
        w2 = W[k2] - W[k1]
        w3 = totW - W[k2]
        if w1 <= 0.0 or w2 <= 0.0 or w3 <= 0.0:
            return None
        wy1 = Wy[k1]
        wy2 = Wy[k2] - Wy[k1]
        wy3 = totWy - Wy[k2]
        b0 = wy1 / w1
        p = wy2 / w2
        b2 = wy3 / w3
        if p <= b0 + 0.14 or p <= b2 + 0.10:
            return None
        rec = (p - b2) / (p - b0)
        if rec < 0.52 or (b2 - b0) > 0.27:
            return None
        sse = totWy2 - (wy1 * b0 + wy2 * p + wy3 * b2)
        return (0.0 if sse < 0.0 else sse, b0, p, b2)

    best_spike = (sse0, -1, -1, mean0, mean0, mean0)
    for k1 in grid_conf:
        for k2 in grid:
            if k2 < k1 + 3 or k2 > m - 3:
                continue
            rs = eval_spike(k1, k2)
            if rs is not None and rs[0] < best_spike[0]:
                best_spike = (rs[0], k1, k2, rs[1], rs[2], rs[3])

    if grid_step > 1 and best_spike[1] >= 0:
        rad = grid_step + 2
        for _ in range(2):
            c1, c2 = best_spike[1], best_spike[2]
            for k1 in range(max(1, c1 - rad), min(c2 - 2, c1 + rad + 1)):
                if not confirmed[k1]:
                    continue
                rs = eval_spike(k1, c2)
                if rs is not None and rs[0] < best_spike[0]:
                    best_spike = (rs[0], k1, c2, rs[1], rs[2], rs[3])
            c1, c2 = best_spike[1], best_spike[2]
            for k2 in range(max(c1 + 3, c2 - rad), min(m - 2, c2 + rad + 1)):
                rs = eval_spike(c1, k2)
                if rs is not None and rs[0] < best_spike[0]:
                    best_spike = (rs[0], c1, k2, rs[1], rs[2], rs[3])

    # ---- Helper: recurring operating level & restart transient checks ----
    def is_recurring_spike(k1: int, k2: int, b0: float, p: float) -> bool:
        high_thr = b0 + 0.70 * (p - b0)
        non_sp_w = W[k1] + (totW - W[k2])
        if non_sp_w <= 0.0:
            return False
        high_w = 0.0
        for seg_s, seg_e in ((0, k1), (k2, m)):
            run_cnt = 0
            run_start = -1
            for idx in range(seg_s, seg_e):
                if cy_sm3[idx] >= high_thr:
                    high_w += w[idx]
                    if run_cnt == 0:
                        run_start = idx
                    run_cnt += 1
                    if run_cnt >= 3 and (ct[idx] - ct[run_start]) >= 2.5:
                        if not after_inactive[c_map[run_start]]:
                            return True
                else:
                    run_cnt = 0
        return (high_w / non_sp_w) >= 0.14

    def is_restart_transient_spike(k1: int, k2: int, b0: float, p: float) -> bool:
        elev_cut = b0 + 0.35 * (p - b0)
        r = k1
        while r < k2 - 1 and cy[r] < elev_cut:
            r += 1
        restart_idx = -1
        for cand in range(k1, min(k2, r + 2)):
            if clean_after_inact[cand]:
                restart_idx = cand
                break
        if restart_idx < 0:
            return False
        dur = ct[k2 - 1] - ct[restart_idx]
        cnt = k2 - restart_idx
        if dur >= 5.0 and cnt >= 7:
            return False
        mid_k = (restart_idx + k2) // 2
        first_h = statistics.median(cy[restart_idx:mid_k]) if mid_k > restart_idx else cy[restart_idx]
        second_h = statistics.median(cy[mid_k:k2]) if k2 > mid_k else cy[k2 - 1]
        if second_h < first_h - 0.05 or cy[k2 - 1] < cy[restart_idx] - 0.08:
            return True
        if dur < 2.5 and cnt <= 4:
            return True
        return False

    # ---- Decision Stage 1: Check spike_recovery ----
    min_persist_sse = min(
        best_step[0], best_ramp_log[0], best_hinge_log[0], best_2stage[0]
    )

    if best_spike[1] >= 0:
        sse_sp, sk1, sk2, sb0, sp_lvl, sb2 = best_spike
        b0_med = weighted_quantile(cy[:sk1], w[:sk1], 0.50)
        p_med = weighted_quantile(cy[sk1:sk2], w[sk1:sk2], 0.50)
        b2_med = weighted_quantile(cy[sk2:], w[sk2:], 0.50)
        delta_sp = max(p_med - b0_med, 0.5 * (p_med + sp_lvl) - b0_med)
        rec_med = (p_med - b2_med) / max(p_med - b0_med, 1e-9)

        # Verify genuinely elevated core of spike has >= 3 readings
        elev_core = [i for i in range(sk1, sk2) if cy[i] >= b0_med + 0.30 * max(p_med - b0_med, 0.14)]
        core_ok = len(elev_core) >= 3 and (ct[elev_core[-1]] - ct[elev_core[0]]) >= 0.8

        sp_res = (
            [cy[i] - sb0 for i in range(sk1)]
            + [cy[i] - sp_lvl for i in range(sk1, sk2)]
            + [cy[i] - sb2 for i in range(sk2, m)]
        )
        sp_mad = compute_mad(sp_res, 0.0)
        res_var = max(sse_sp / max(totW, 1e-9), 1e-6)
        f_stat = (sse0 - sse_sp) / res_var

        spike_ok = (
            core_ok
            and delta_sp >= max(MIN_LOG_CHANGE, 2.2 * sp_mad)
            and (p_med - b0_med) >= 0.14
            and rec_med >= 0.50
            and (b2_med - b0_med) <= 0.26
            and f_stat >= 16.0
            and sse_sp < 0.85 * min_persist_sse
            and not is_restart_transient_spike(sk1, sk2, b0_med, p_med)
            and not is_recurring_spike(sk1, sk2, b0_med, p_med)
        )
        if spike_ok:
            k_on = sk1
            back_thr = b0_med + 0.35 * (p_med - b0_med)
            while k_on > 1 and confirmed[k_on - 1] and cy[k_on - 1] >= back_thr:
                k_on -= 1
            onset = max(t_min, min(t_max, mid_t[k_on]))
            return {"label": "spike_recovery", "onset_time": round(onset, 6)}

    # ---- Decision Stage 2: Check persistent upward change (step_stable vs sustained_rise) ----
    if min_persist_sse < sse0:
        best_p_idx = best_step[1]
        best_p_sse = best_step[0]
        for cand_sse, cand_k in (
            (best_ramp_log[0], best_ramp_log[1]),
            (best_hinge_log[0], best_hinge_log[1]),
            (best_2stage[0], best_2stage[1]),
        ):
            if cand_k >= 0 and cand_sse < best_p_sse:
                best_p_sse = cand_sse
                best_p_idx = cand_k

        if best_p_idx >= 0:
            pre_y = cy[:best_p_idx]
            pre_w = w[:best_p_idx]
            post_y = cy[best_p_idx:]
            post_w = w[best_p_idx:]
            post_t = ct[best_p_idx:]

            pre_med = weighted_quantile(pre_y, pre_w, 0.50)
            pre_q75 = weighted_quantile(pre_y, pre_w, 0.75)
            post_med = weighted_quantile(post_y, post_w, 0.50)
            post_q75 = weighted_quantile(post_y, post_w, 0.75)

            t_post_span = post_t[-1] - post_t[0]
            t_tail_cut = post_t[-1] - max(3.0, 0.30 * t_post_span)
            end_start = bisect.bisect_left(post_t, t_tail_cut)
            if len(post_y) - end_start < 4:
                end_start = max(0, len(post_y) - 4)
            end_med = weighted_quantile(post_y[end_start:], post_w[end_start:], 0.50)

            delta_tot = max(post_med, end_med) - pre_med

            # Guard against Rule C / unconfirmed late tail masquerading as a hinge:
            # If an unconfirmed tail starts at unconf_tail_s, require genuine elevation
            # strictly BEFORE unconf_tail_s to confirm an earlier persistent change!
            tail_only_departure = False
            if unconf_tail_s is not None:
                if best_p_idx >= unconf_tail_s:
                    tail_only_departure = True
                else:
                    mid_post_y = cy[best_p_idx:unconf_tail_s]
                    mid_post_w = w[best_p_idx:unconf_tail_s]
                    if len(mid_post_y) < 3:
                        tail_only_departure = True
                    else:
                        mid_post_med = weighted_quantile(mid_post_y, mid_post_w, 0.50)
                        mid_post_q75 = weighted_quantile(mid_post_y, mid_post_w, 0.75)
                        if (mid_post_med - pre_med) < 0.11 and (
                            mid_post_q75 - pre_med
                        ) < 0.15:
                            tail_only_departure = True

            res_var = max(best_p_sse / max(totW, 1e-9), 1e-6)
            res_rms = math.sqrt(res_var)
            r2_best = 1.0 - best_p_sse / sse0 if sse0 > 0 else 0.0
            f_like = (sse0 - best_p_sse) / res_var

            tot_pre_w = sum(pre_w)
            check_lvl = post_med - 0.35 * max(post_med - pre_med, 0.0)
            pre_high_w = sum(
                wi for yi, wi in zip(cy_sm3[:best_p_idx], pre_w) if yi >= check_lvl
            )
            frac_pre_high = pre_high_w / tot_pre_w if tot_pre_w > 0 else 0.0
            is_recurring_step = (
                frac_pre_high >= 0.18
                and (post_q75 - pre_q75) < 0.12
                and (end_med - pre_q75) < 0.12
            )

            persist_ok = (
                not tail_only_departure
                and delta_tot >= MIN_LOG_CHANGE
                and (post_med - pre_med) >= 0.10
                and (end_med - pre_med) >= 0.14
                and delta_tot >= 1.9 * res_rms
                and (r2_best >= 0.22 or f_like >= 24.0)
                and not is_recurring_step
            )

            if persist_ok:
                sse_plat = min(best_step[0], best_ramp_log[0])
                r2_hinge_log = 1.0 - best_hinge_log[0] / sse0 if sse0 > 0 else 0.0
                r2_hinge_lin = (
                    1.0 - best_hinge_lin[0] / sse0_lin if sse0_lin > 0 else 0.0
                )
                r2_ramp_lin = (
                    1.0 - best_ramp_lin[0] / sse0_lin if sse0_lin > 0 else 0.0
                )

                if best_ramp_log[1] >= 0 and best_ramp_log[0] <= 0.90 * best_step[0]:
                    k_plat = best_ramp_log[2]
                else:
                    k_plat = best_step[1]

                plat_t = ct[k_plat:]
                plat_y = cy[k_plat:]
                plat_w = w[k_plat:]
                plat_span = plat_t[-1] - plat_t[0]

                plat_gain = 0.0
                late_gain = 0.0
                plat_rho = 0.0
                if len(plat_t) >= 5 and plat_span > 1.0:
                    pw = sum(plat_w)
                    pt_m = sum(wi * ti for wi, ti in zip(plat_w, plat_t)) / pw
                    py_m = sum(wi * yi for wi, yi in zip(plat_w, plat_y)) / pw
                    num = sum(
                        wi * (ti - pt_m) * (yi - py_m)
                        for wi, ti, yi in zip(plat_w, plat_t, plat_y)
                    )
                    den = sum(wi * (ti - pt_m) ** 2 for wi, ti in zip(plat_w, plat_t))
                    if den > 1e-12:
                        plat_gain = (num / den) * plat_span
                    c1_t = plat_t[0] + 0.35 * plat_span
                    c2_t = plat_t[0] + 0.65 * plat_span
                    i1 = max(2, bisect.bisect_right(plat_t, c1_t))
                    i2 = min(len(plat_t) - 2, bisect.bisect_left(plat_t, c2_t))
                    if i1 <= len(plat_t) and 0 <= i2 < len(plat_t):
                        m_early = weighted_quantile(plat_y[:i1], plat_w[:i1], 0.50)
                        m_late = weighted_quantile(plat_y[i2:], plat_w[i2:], 0.50)
                        late_gain = m_late - m_early
                    plat_rho = spearman_corr(plat_y)

                g1_2s = g2_2s = imp_2s = 0.0
                if best_2stage[1] >= 0:
                    _, k1_2s, k2_2s, _, b1_2s, b2_2s = best_2stage
                    t0_2s = mid_t[k1_2s]
                    t1_2s = ct[k2_2s]
                    g1_2s = b1_2s * (t1_2s - t0_2s)
                    g2_2s = b2_2s * (ct_end - t1_2s)
                    imp_2s = (sse_plat - best_2stage[0]) / max(sse_plat, 1e-9)

                hinge_beats_step = (
                    best_hinge_log[1] >= 0 and best_hinge_log[0] < 0.72 * best_step[0]
                )
                lin_hinge_beats_ramp = (
                    best_hinge_lin[1] >= 0
                    and r2_hinge_lin > max(r2_ramp_lin, 0.50)
                    and best_hinge_log[0] < 0.85 * best_step[0]
                )
                plateau_keeps_rising = (
                    imp_2s >= 0.14
                    and g2_2s >= max(0.10, 0.14 * (g1_2s + g2_2s))
                    and plat_gain >= 0.09
                    and late_gain >= 0.07
                    and plat_rho >= 0.30
                )
                log_hinge_beats_ramp = (
                    best_hinge_log[1] >= 0
                    and best_hinge_log[0] <= 1.05 * best_ramp_log[0]
                    and best_hinge_log[0] < 0.75 * best_step[0]
                    and (plat_gain >= 0.08 or late_gain >= 0.08)
                )
                # 4. Parsimony: 3-param hinge crushes step, and 4-param plateau barely improves on hinge
                hinge_parsimony = (
                    best_hinge_log[1] >= 0
                    and best_hinge_log[0] < 0.65 * best_step[0]
                    and (
                        best_hinge_log[0] <= 1.20 * best_ramp_log[0]
                        or (
                            best_hinge_lin[1] >= 0
                            and best_hinge_lin[0] <= 1.20 * best_ramp_lin[0]
                        )
                    )
                )

                is_sustained = (
                    lin_hinge_beats_ramp
                    or log_hinge_beats_ramp
                    or plateau_keeps_rising
                    or hinge_parsimony
                    or (hinge_beats_step and plat_gain >= 0.12 and late_gain >= 0.10)
                )

                if is_sustained:
                    # Compare linear hinge and log hinge apples-to-apples in log space
                    sse_hl_in_log = sse0
                    if best_hinge_lin[1] >= 0:
                        _, k_hl, a_hl, b_hl = best_hinge_lin
                        t0_hl = mid_t[k_hl]
                        acc_s = 0.0
                        for i in range(m):
                            dt_i = ct[i] - t0_hl
                            pred_lin = a_hl + (b_hl * dt_i if dt_i > 0.0 else 0.0)
                            pred_log = base_shift + math.log(
                                pred_lin if pred_lin > 1e-9 else 1e-9
                            )
                            diff = cy_rob[i] - pred_log
                            acc_s += w[i] * diff * diff
                        sse_hl_in_log = acc_s

                    best_1stage_sse = min(best_hinge_log[0], sse_hl_in_log)
                    if (
                        best_2stage[1] >= 0
                        and imp_2s >= 0.25
                        and best_2stage[0] < 0.75 * best_1stage_sse
                        and g1_2s >= max(0.12, 0.15 * (g1_2s + g2_2s))
                        and g2_2s >= max(0.12, 0.15 * (g1_2s + g2_2s))
                    ):
                        k_on = best_2stage[1]
                    elif best_hinge_lin[1] >= 0 and sse_hl_in_log <= best_hinge_log[0]:
                        k_on = best_hinge_lin[1]
                    elif best_hinge_log[1] >= 0:
                        k_on = best_hinge_log[1]
                    else:
                        k_on = best_p_idx
                    onset = max(t_min, min(t_max, mid_t[k_on]))
                    return {"label": "sustained_rise", "onset_time": round(onset, 6)}
                else:
                    if (
                        best_ramp_log[1] >= 0
                        and best_ramp_log[0] <= 0.82 * best_step[0]
                    ):
                        r2_rl = 1.0 - best_ramp_log[0] / sse0 if sse0 > 0 else 0.0
                        if best_ramp_lin[1] >= 0 and r2_ramp_lin > r2_rl + 0.015:
                            k_on = best_ramp_lin[1]
                        else:
                            k_on = best_ramp_log[1]
                    else:
                        k_on = best_step[1]
                    onset = max(t_min, min(t_max, mid_t[k_on]))
                    return {"label": "step_stable", "onset_time": round(onset, 6)}

    # ---- Decision Stage 3: No confirmed change -> Check Rule C & ambiguous zone ----
    if unconf_tail_s is not None:
        return {"label": "insufficient_data", "onset_time": None}

    return {"label": "no_change", "onset_time": None}


def main() -> None:
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for in_file in sorted(in_dir.glob("*.in")):
        with in_file.open("r", encoding="utf-8") as f:
            data = json.loads(f.read())
        result = classify_series(data["timestamps"], data["values"])
        out_file = out_dir / f"{in_file.stem}.out"
        with out_file.open("w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
