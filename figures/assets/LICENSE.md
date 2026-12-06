# Third-party artwork used in the figures

## mouse_nih_bioart_279.svg

- **What**: "Lab Mouse", a side-profile laboratory mouse drawing.
- **Source**: NIH BioArt Source (https://bioart.niaid.nih.gov/), item 279, retrieved
  2026-12-06 via Wikimedia Commons:
  https://commons.wikimedia.org/wiki/File:Lab_Mouse_(NIH_BioArt_279_-_631466).svg
- **Licence**: **Public domain**. Wikimedia Commons records the file as public domain;
  NIH BioArt Source provides its images free of copyright for scientific and educational
  use. No permission is required to publish it.
- **Credit line used in the figure legend**: "mouse drawing, NIH BioArt Source (public domain)".
  NIH asks that BioArt images be credited even though credit is not legally required, so the
  legend carries it.
- **Modification**: converted to greyscale by figures/fig_protocol.py so that the figure keeps
  one-colour-one-meaning (see figures/paper_style.py). The artwork itself is unaltered.


## flir_KK046_230309_snout.png

Not third-party artwork: our own data, kept here so the figure script is reproducible.

- **Source**: `/mnt/haeslerlabwip2024/haeslerlabwip2023/preprocessed_data/FLIR_sorted/230309_KK046/072649-068_17_36_51_898.mat`, variable `raw_data` (240 x 320 x 722, uint16), frame 640.
- **Animal / session**: KK046 (mouse 2), 2023-03-09, the first inhibition session.
- **Processing**: cropped to rows 35--195 and columns 56--276, contrast stretched to the 0.5--99.5 percentile of the crop, written as 8-bit greyscale. No other change; the raw share was only read.
- **Extracted**: 2026-12-06.
