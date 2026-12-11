"""Is the burst result knife-edge at 6 inhalations/s?

  /opt/conda/envs/ece/bin/python -s scripts/burst_threshold_sweep.py

Wesson et al. 2008 (Chem Senses 33:581-596) report, in MICE: quiescent breathing 3-5 Hz,
exploratory sniffing 8-10 Hz, bouts of 9-13 Hz, and -- decisively for us -- "no obvious
dichotomy between different modes of sniffing behavior". The bands grade into each other,
so 6 inhalations/s is a CONVENTION, not a natural boundary, and the paper owes the reader
a demonstration that the result does not live or die by it.

Two measures, deliberately: the paper's headline "burst fraction" is the fraction of
intervals shorter than 1/thr with NO run requirement; "bout occupancy" additionally
demands >= 3 consecutive fast cycles. The run-based one goes sparse at high thresholds
(occupancy ~0.01 at 8/s), so its p-values swing; that is a property of the measure, not
instability of the finding. Sweep the one the paper actually quotes.
"""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external" / "Sniff"))
import sniff_tools as st

DATA = Path(os.environ.get("SNIFF_CLAMP_DATA",
                           "/mnt/haesler_scratch/users/cagatay/external/haesler/sniff-clamp/data"))
NFRAMES, SR = 722, 60
LIGHT_WIN, BSLN_WIN = (4.2, 8.2), (0.2, 4.2)
MIN_BOUT, NPERM = 3, 10000
RNG = np.random.default_rng(20261209)
SESS = {"inhibition 0.25-2 Hz": ["230315_KK045", "230315_KK046"],
        "inhibition 4-10 Hz":   ["230309_KK045", "230309_KK046"]}

def runs(flag, n):
    out = np.zeros(len(flag), bool); r = 0
    for i, x in enumerate(flag):
        r = r + 1 if x else 0
        if r >= n: out[i - r + 1:i + 1] = True
    return out

def occ(row, thr_hz):
    lo, hi = int(BSLN_WIN[0] * SR), int(LIGHT_WIN[1] * SR)
    fr = np.flatnonzero(row[lo:hi]) + lo
    if fr.size < 8: return None
    dur, start = np.diff(fr) / SR, fr[:-1]
    edge = int(LIGHT_WIN[0] * SR)
    b, l = start < edge, start >= edge
    if b.sum() < 3 or l.sum() < 3: return None
    inb = runs(dur < 1 / thr_hz, MIN_BOUT)
    return inb[b].mean(), inb[l].mean()


def burst_fraction(row, win, thr_hz):
    """The PAPER's measure: fraction of inter-inhalation intervals shorter than 1/thr."""
    lo, hi = int(win[0] * SR), int(win[1] * SR)
    fr = np.flatnonzero(row[lo:hi])
    if fr.size < 3:
        return np.nan
    return float((np.diff(fr) / SR < 1 / thr_hz).mean())

def perm(d):
    d = np.asarray(d); obs = d.mean()
    null = (RNG.choice([-1., 1.], size=(NPERM, d.size)) * d).mean(axis=1)
    return obs, (np.abs(null) >= abs(obs)).mean()

print("BOUT OCCUPANCY (>= 3 consecutive fast cycles) -- sparse at high thr, see docstring")
print(f"{'session':22s} {'mouse':6s} {'thr':>4s} {'n':>3s}  base   light   change     p")
for label, ss in SESS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in ss])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, 1, 4.2, list(LIGHT_WIN), .5, classic_tracker=False)
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int)
        for thr in (5., 6., 7., 8.):
            v = [occ(ons[t - 1, :, m], thr) for t in idx[freq > 0]]
            v = [x for x in v if x is not None]
            bl = np.array([a for a, _ in v]); li = np.array([b for _, b in v])
            o, p = perm(li - bl)
            print(f"{label:22s} {mouse:6s} {thr:4.0f} {len(v):3d}  {bl.mean():.3f}  {li.mean():.3f}  "
                  f"{o:+.3f}  p={p:.4f}" + ("  *" if p < .05 else ""))


print("\nPAPER'S BURST FRACTION (intervals < 1/thr, no run requirement) -- the headline measure")
print(f"{'session':22s} {'mouse':6s} {'thr':>4s} {'n':>3s}  base   light   change     p")
for label, ss in SESS.items():
    sniffs = st.import_sniff_mat_select([str(DATA / s) for s in ss])
    ons, *_ = st.bin_sniff(sniffs, NFRAMES, 1, 4.2, list(LIGHT_WIN), .5, classic_tracker=False)
    for m, d in enumerate(sniffs):
        mouse = re.search(r"KK\d+", str(d["unique_id"])).group(0)
        freq = np.atleast_1d(d["trial_led_freq"]).astype(float)
        idx = np.atleast_1d(d["trial_idx"]).astype(int)
        for thr in (5., 6., 7., 8.):
            tr = idx[freq > 0]
            b = np.array([burst_fraction(ons[t - 1, :, m], BSLN_WIN, thr) for t in tr])
            l = np.array([burst_fraction(ons[t - 1, :, m], LIGHT_WIN, thr) for t in tr])
            d_ = (l - b)[~np.isnan(l - b)]
            o, p = perm(d_)
            print(f"{label:22s} {mouse:6s} {thr:4.0f} {d_.size:3d}  {np.nanmean(b):.3f}  "
                  f"{np.nanmean(l):.3f}  {o:+.3f}  p={p:.4f}" + ("  *" if p < .05 else ""))
