# Vibration Trend Classification (`main.py`)

make.fun entry for classifying vibration amplitude time series and estimating change onset.

## Overview

`main.py` classifies each vibration time series into one of five labels and estimates when the baseline first departs:

- `sustained_rise`: baseline rises through the end (linear, accelerating, slowing, or two-stage)
- `step_stable`: baseline shifts to a persistent higher plateau (abrupt, across an inactive gap, or via a finite ramp)
- `spike_recovery`: multi-reading, multi-day elevation that peaks and recovers toward the prior baseline
- `no_change`: essentially stable baseline (ignoring temporary effects and negligible drift)
- `insufficient_data`: series fails minimum data/span rules or only shows an unconfirmed late tail

## I/O Contract

- **Input**: reads all `*.in` files from `MAKEFUN_INPUT_DIR` (default `/input`). Each file is a UTF-8 JSON line with equal-length arrays `{"timestamps": [...], "values": [...]}` (strictly increasing elapsed days in `[0, 3650]`, finite positive amplitudes `<= 1e6`, length 4–30000).
- **Output**: writes a matching `<stem>.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`) containing a single UTF-8 JSON line `{"label": ..., "onset_time": ...}`.
  - For change labels (`sustained_rise`, `step_stable`, `spike_recovery`), `onset_time` is a finite float within `[timestamps[0], timestamps[-1]]`.
  - For `no_change` and `insufficient_data`, `onset_time` is `null`.

## Method

1. **Floor / inactive separation**: Transforms amplitudes to `log(v)` and searches for a low-floor split using top adjacent sorted log-gaps and (for `n >= 40`) a 60-bin smoothed-histogram bimodal valley detector. Low-floor runs of length `>= 3` or at the start/end of the series are dropped as inactive; transitions after inactive runs or large sampling gaps (`>= max(5, 5 * med_dt)` days) are flagged as potential restarts.
2. **Glitch handling**: Short interior low-floor drops (1–2 points), isolated single-point outliers (checked against 3-neighbor medians and MAD of first differences), interior 2-point sharp low drops, and extreme boundary outliers are marked as glitches. Glitches are excluded from curve fitting but retained in the active timestamp array for Rules A/B/C and onset bracketing.
3. **Rules A/B/C and confirmation bounds**:
   - **Rules A & B** (checked first): `< 15` active readings or active time span `< 14` days returns `insufficient_data` (as does `< 8` clean non-glitch readings).
   - **Confirmation bounds**: candidate change onsets must have `>= 6` active readings spanning `>= 10` days strictly before onset and `>= 7` active readings spanning `>= 14` days at or after onset.
   - **Rule C & ambiguous zone**: if no earlier confirmed change exists, a contiguous elevated tail at the end of clean readings (excluding decaying restart transients and returns to earlier high regimes) with 2–5 elevated readings and `< 7` days from bracket midpoint to last active time—or in the ambiguous zone (6 post-onset readings or `< 14` days post-onset span)—returns `insufficient_data`; otherwise `no_change`.
4. **Log-space change-point model fitting**: Clean readings receive bounded time-support weights (neutralizing sampling bursts) and light Winsorization around a 5-point rolling median. Prefix-sum weighted least squares fits five upward models across confirmed onset indices:
   - Step (`flat -> flat`) in log space
   - Single-stage hinge (`flat -> linear rise`) in log and normalized linear spaces
   - Ramp-plateau (`flat -> ramp -> plateau`) in log and linear spaces (coarse grid + 2-pass coordinate descent)
   - 2-stage sustained rise (`flat -> slope1 -> slope2`) in log space via a closed-form 3x3 solver (coarse grid + 2-pass coordinate descent)
   - 3-segment spike-recovery (`baseline -> peak -> recovered`) in log space (coarse grid + 2-pass coordinate descent)

   Decision stages test `spike_recovery` first (requiring an elevated core, recovery, fit advantage over persistent models, and passing restart-transient and recurring-level filters), then persistent change (`sustained_rise` vs `step_stable`, using hinge/2-stage vs step/ramp-plateau fits plus post-plateau slope, late gain, and Spearman rank correlation), and finally Rule C / `no_change`.
5. **Bracket-midpoint onset**: For confirmed changes, `onset_time` is computed as the midpoint `0.5 * (active_ts[ai - 1] + active_ts[ai])` between the first post-onset active reading and the preceding active reading (clamped to `[t_min, t_max]` and rounded to 6 decimals).

## Requirements

- Python 3.13
- Python standard library only (`bisect`, `json`, `math`, `os`, `pathlib`, `statistics`)

## Local Dev Check

Run the local test harness against `./examples` (verifies output schema, labels, ±4-day bracketed onset tolerance, per-case 1.2s time cap, and batch mode):

```bash
python3 run_dev.py
```

To run `main.py` directly on custom directories:

```bash
MAKEFUN_INPUT_DIR=./examples MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```
