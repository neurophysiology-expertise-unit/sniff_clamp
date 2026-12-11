#!/usr/bin/env python
"""Claim 1-3 of the sniff-clamp method paper, with Kacper's own functions.

  /opt/conda/envs/ece/bin/python -s scripts/freq_response.py

Pre-registered prediction (poster + submitted abstract, 2026-12-06):
  1. Red-light stimulation (trial_opto == +1) raises the inhalation rate above the 0 Hz control in both mice.
  2. The evoked rate saturates near 6 inhalations/s.
  3. Unilateral blue-light inhibition (trial_opto == -1) does not measurably lower the resting rate.
Metric: mean inhalations/s in the stimulation window (4.2-8.2 s), per trial, from st.bin_sniff.
Null for 3: the 95 % CI of (LED - control) includes 0 in both mice.
n = 2 mice; every animal is reported separately and no population claim is made.

Analysis settings are Kacper's published ones (external/Sniff/breath_control.py), not re-derived.
"""
import sys, csv
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st  # noqa: E402  v1: the version breath_control.py used for the poster

DATA = Path("/mnt/haeslerlabwip2024/haeslerlabwip2023/postprocessed_data")
OUT = Path(os.environ.get("SNIFF_CLAMP_OUT",
                          "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/freq_response"))
NFRAMES, SIGMA, BINSIZE, EST_LAT = 722, 0.25, 0.5, 0.2   # breath_control.py
BSLN_START, ODOR_START, THE_BIN = 1, 4 + EST_LAT, [4.2, 8.2]
SETS = {  # claim -> sessions (one per mouse)
    "stim_noodor":   ["230313_KK045", "230313_KK046"],
    "inhib_noodor":  ["230309_KK045", "230309_KK046"],
    "inhib_slow":    ["230315_KK045", "230315_KK046"],
    "stim_odor":     ["230316_KK045", "230316_KK046"],
}


def rates(sessions):
    """Per trial: LED frequency, absolute inhalation rate in the window, and the
    baseline-subtracted rate (st.bin_sniff subtracts the 1 s - odour-onset baseline)."""
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in sessions])
    ons, _, _, _, mybin = st.bin_sniff(sniffs, NFRAMES, BSLN_START, ODOR_START,
                                       THE_BIN, BINSIZE, classic_tracker=False)
    sr = int(sniffs[0]["samp_freq"])
    lo, hi = int(THE_BIN[0] * sr), int(THE_BIN[1] * sr)
    for m, d in enumerate(sniffs):
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int) - 1
        absolute = ons[idx, lo:hi, m].sum(axis=1) / (THE_BIN[1] - THE_BIN[0])
        yield str(d["unique_id"]), freq, absolute, mybin[idx, m]


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sessions in SETS.items():
        for mouse, freq, absolute, delta in rates(sessions):
            ctrl = absolute[freq == 0]
            for f in np.unique(freq):
                sel = freq == f
                rows.append(dict(condition=name, mouse=mouse, led_hz=f, n_trials=int(sel.sum()),
                                 inh_per_s=round(float(absolute[sel].mean()), 3),
                                 ci95=round(float(ci95(absolute[sel])), 3),
                                 vs_baseline=round(float(delta[sel].mean()), 3),
                                 delta_vs_0hz=round(float(absolute[sel].mean() - ctrl.mean()), 3)))
    with (OUT / "freq_response.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    for name in SETS:
        print(f"\n== {name}")
        for r in (r for r in rows if r["condition"] == name):
            print(f"  {r['mouse']:18s} {r['led_hz']:5.2f} Hz  {r['inh_per_s']:5.2f} +/- {r['ci95']:4.2f} inh/s"
                  f"  (n={r['n_trials']:3d} tr)  vs baseline {r['vs_baseline']:+5.2f}  vs 0 Hz {r['delta_vs_0hz']:+5.2f}")
    print(f"\nwrote {OUT/'freq_response.csv'}  ({len(rows)} rows)")

    # the claims, checked rather than asserted
    def peak(cond):
        return {m: max(r["inh_per_s"] for r in rows if r["condition"] == cond and r["mouse"] == m)
                for m in {r["mouse"] for r in rows if r["condition"] == cond}}
    print("\nCLAIM 1 (stimulation raises rate):",
          {m: f"peak {v:.2f} inh/s" for m, v in peak("stim_noodor").items()})
    print("CLAIM 2 (saturates near 6 inh/s): plateau =", peak("stim_noodor"))
    for cond in ("inhib_noodor", "inhib_slow"):
        d = [r for r in rows if r["condition"] == cond and r["led_hz"] > 0]
        print(f"CLAIM 3 ({cond}): largest drop vs 0 Hz = {min(r['delta_vs_0hz'] for r in d):+.2f} inh/s;"
              f" CI includes 0 in {sum(abs(r['delta_vs_0hz']) < r['ci95'] for r in d)}/{len(d)} frequency steps")


if __name__ == "__main__":
    main()
