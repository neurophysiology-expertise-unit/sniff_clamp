#!/usr/bin/env python
"""Does unilateral preBotC inhibition slow breathing at all? A specification grid.

  /opt/conda/envs/ece/bin/python -s scripts/inhibition_multiverse.py

WHY THIS IS A GRID AND NOT A SEARCH
Sebastian's comment was that inhibition did not work while excitation did. The question
"is there a tendency if we smooth differently" can be answered two ways: try settings until
one gives p < 0.05 (which manufactures a result at this sample size), or run EVERY setting
and report the whole surface. This script does the second. The conclusion is read off the
whole grid, never off its best cell, and the full grid is written to CSV so the paper can
show it.

PRE-REGISTERED, before looking (2026-12-06):
  Prediction (Sebastian / poster): no reliable decrease in breathing rate under unilateral
    blue-light inhibition, at any smoothing or window.
  Metric: mean instantaneous inhalation rate (Gaussian-smoothed onset train, st.ins_sniff
    rules: gaussian_filter1d(sigma*sr, mode='reflect') * sr) inside the window, per trial,
    minus that trial's own pre-light baseline (1 s -> light onset).
  Effect: mean(LED trials) - mean(0 Hz control trials), in inhalations/s. Negative = slowing.
  Test: permutation of the LED/control trial label within a session, 10,000 draws, two-sided.
    Trial labels are exchangeable within a session; animals are NOT pooled (n = 2).
  Decision rule, fixed in advance: a "tendency" counts only if the sign is negative in BOTH
    mice in a CLEAR MAJORITY of the grid (>= 75 % of specifications). Isolated cells do not count.
  Multiplicity: reported as the fraction of specifications below 0.05, against the ~5 % expected
    by chance alone. No single cell is quoted as "the" p-value.
"""
import sys, csv, itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
OUT = Path(os.environ.get("SNIFF_CLAMP_OUT",
                          "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/inhibition_multiverse"))
NFRAMES, SR, EST_LAT = 722, 60, 0.2
BSLN_START, LIGHT_ON = 1, 4 + EST_LAT
SIGMAS = [0.10, 0.15, 0.25, 0.40, 0.60]            # 0.25 = Kacper's published setting
WINDOWS = {"full_4.2-8.2": (4.2, 8.2), "early_4.2-5.2": (4.2, 5.2), "mid_5.2-6.2": (5.2, 6.2),
           "late_6.2-8.2": (6.2, 8.2), "light_only_4.2-6.2": (4.2, 6.2)}
SESSIONS = {"inhib_fast_4-10Hz": ["230309_KK045", "230309_KK046"],
            "inhib_slow_0.25-2Hz": ["230315_KK045", "230315_KK046"],
            "POSITIVE_CONTROL_stim": ["230313_KK045", "230313_KK046"]}
NPERM, RNG = 10000, np.random.default_rng(20261206)


def trial_rates(onsets, sigma, win):
    """Baseline-subtracted mean rate in the window, per trial (ins_sniff's own rules)."""
    g = gaussian_filter1d(onsets, sigma * SR, axis=1, mode="reflect") * SR
    bsl = g[:, int(BSLN_START * SR):int(LIGHT_ON * SR)].mean(axis=1)
    return g[:, int(win[0] * SR):int(win[1] * SR)].mean(axis=1) - bsl


def perm_p(a, b):
    """Two-sided permutation test on the difference of means."""
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b]); n = a.size
    diffs = np.empty(NPERM)
    for i in range(NPERM):
        p = RNG.permutation(pool)
        diffs[i] = p[:n].mean() - p[n:].mean()
    return obs, (np.abs(diffs) >= abs(obs) - 1e-12).mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cond, sessions in SESSIONS.items():
        sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sessions])
        ons, *_ = st.bin_sniff(sniffs, NFRAMES, BSLN_START, LIGHT_ON, [4.2, 8.2], 0.5,
                               classic_tracker=False)
        for m, d in enumerate(sniffs):
            mouse = str(d["unique_id"])
            freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
            idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
            o = ons[idx, :, m]
            for sigma, (wname, win) in itertools.product(SIGMAS, WINDOWS.items()):
                r = trial_rates(o, sigma, win)
                ctrl = r[freq == 0]
                led = r[freq > 0]                      # all light frequencies pooled
                eff, p = perm_p(led, ctrl)
                rows.append(dict(condition=cond, mouse=mouse, sigma_s=sigma, window=wname,
                                 n_led=led.size, n_ctrl=ctrl.size,
                                 effect_inh_per_s=round(float(eff), 4), p_perm=round(float(p), 4)))
    with (OUT / "multiverse.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"{len(rows)} specifications -> {OUT/'multiverse.csv'}\n")
    for cond in SESSIONS:
        sel = [r for r in rows if r["condition"] == cond]
        mice = sorted({r["mouse"] for r in sel})
        print(f"== {cond}  ({len(sel)} specs, {len(mice)} mice)")
        for m in mice:
            s = [r for r in sel if r["mouse"] == m]
            neg = sum(r["effect_inh_per_s"] < 0 for r in s)
            sig = sum(r["p_perm"] < 0.05 for r in s)
            e = [r["effect_inh_per_s"] for r in s]
            print(f"  {m:18s} effect {np.median(e):+6.3f} inh/s (range {min(e):+.3f} to {max(e):+.3f});"
                  f" negative in {neg}/{len(s)}; p<0.05 in {sig}/{len(s)}")
        # the pre-registered decision rule
        by_mouse = [[r["effect_inh_per_s"] < 0 for r in sel if r["mouse"] == m] for m in mice]
        both = sum(all(col) for col in zip(*by_mouse))
        n = len(by_mouse[0])
        verdict = "TENDENCY" if both >= 0.75 * n else "no consistent tendency"
        print(f"  -> negative in BOTH mice in {both}/{n} specifications = {verdict}\n")


if __name__ == "__main__":
    main()
