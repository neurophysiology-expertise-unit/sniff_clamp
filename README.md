# sniff-clamp

Analysis code for the sniff-clamp study: optogenetic control of breathing through the preBötzinger complex,
used to dissociate sniffing from stimulus novelty in head-fixed mice.

Çağatay Aydın, Sofie Luijten, Sebastian Haesler, Kacper Kondrakiewicz.
Corresponding authors: Çağatay Aydın and Kacper Kondrakiewicz.

Two papers draw on this repository: a research paper, and a JoVE Method Article describing the protocol.

## What produces what

`results/` holds the analysis of record — the CSVs the papers quote. Re-running a script overwrites its own
CSV; the figures read from `results/`, so the number in a figure and the number in the text always agree.

| Script | Question | Output |
|---|---|---|
| `scripts/freq_response.py` | Does red-light excitation drive breathing, and does it saturate? | `freq_response/` |
| `scripts/pattern_inhibition.py` | Does inhibition change the *pattern* of breathing rather than its mean rate? | `results/pattern.csv` |
| `scripts/baseline_rate.py` | Do the two mice differ in basal breathing, before any light? | `results/baseline_rate.csv` |
| `scripts/trial_structure.py` | Matched-baseline trials, trial order, habituation | `results/trial_structure.csv` |
| `scripts/burst_threshold_sweep.py` | Is the bout result knife-edge at 6 inhalations/s? (sweep 5–8) | stdout |
| `scripts/burst_definition_check.py` | Does the result hold under three bout definitions, including the published one? | `results/burst_definition_check.csv` |
| `scripts/bursty_trials_only.py` | Restricted to trials that actually burst, do both mice answer alike? | `results/bursty_trials_only.csv` |
| `scripts/inhibition_multiverse.py` | The specification grid behind step 9.5 of the protocol | `inhibition_multiverse/` |
| `figures/fig_protocol.py` | JoVE Figure 1 (targeting, rig, timeline) | `Figure_1.pdf/svg/png` |
| `figures/fig_results.py` | JoVE Figure 2 (representative results) | `Figure_2.*` + `Figure_2_stats.csv` |
| `scripts/figures.py` | Figures 2–6 of the research paper | `figures/` |

`figures/fig_results.py` does not re-run any statistical test. It reads effect sizes and p-values from
`results/pattern.csv` and asserts that the data it plots still match them. Re-drawing a permutation test
gives a slightly different p (Monte Carlo error over 10,000 sign flips), and a paper must not carry two
p-values for one result.

## Data

The recordings are not in git. Scripts default to the lab share and honour two environment variables:

```
export SNIFF_CLAMP_DATA=/path/to/sniff-clamp/data     # thermal-camera sniff .mat files
export SNIFF_CLAMP_OUT=/path/to/outputs               # where a script writes its CSV
```

`scripts/freq_response.py` reads the postprocessed session files from a separate lab share and is not
covered by `SNIFF_CLAMP_DATA`.

## Setup

```
git clone --recurse-submodules https://github.com/neurophysiology-expertise-unit/sniff_clamp.git
# or, after a plain clone:
git submodule update --init
```

`external/Sniff/` is Kacper Kondrakiewicz's sniffing-analysis library
([KacperKon/Sniff](https://github.com/KacperKon/Sniff)), included as a submodule pinned at `965affd`
(2026-11-20). That code is his and carries no licence of its own, so it is referenced here and never
copied. To change it, open a pull request upstream, then move the pin.

Requires Python 3.9+, numpy, scipy and matplotlib.

## License

MIT (see `LICENSE`). This covers the code in this repository only. `external/Sniff/` is a
submodule and carries its own terms; the NIH BioArt drawing in `figures/assets/` is public
domain.

## Figure assets

`figures/assets/` contains a mouse drawing from NIH BioArt (public domain; see
`figures/assets/LICENSE.md`) and one thermal-camera frame from the study's own recordings.
