# sniff-clamp

Analysis code for the sniff-clamp paper (an optogenetic experiment on breathing in mice) and for the JoVE Method Article
that follows it.

Authors: Çağatay Aydın, Sofie [surname], Sebastian Haesler, Kacper Kondrakiewicz.
Corresponding authors: Çağatay Aydın and Kacper Kondrakiewicz.

## Layout
- `external/Sniff/`: Kacper Kondrakiewicz's sniffing-analysis functions
  ([KacperKon/Sniff](https://github.com/KacperKon/Sniff)), included as a git submodule pinned at `965affd` (2026-11-20).
  The code is his and carries no licence, so it is referenced here and not copied. To change it, open a pull request
  upstream, then move the pin.
- Paper analysis code goes in this repository. The data stay out of git, and the manuscript text lives in the
  neubrain vault (`projects/sniff-clamp/`).

## Setup
```
git clone --recurse-submodules git@github.com:neurophysiology-expertise-unit/sniff_clamp.git
# or, after a plain clone:
git submodule update --init
```
In Python, add `external/Sniff` to `sys.path` and `import sniff_tools2 as st`.
