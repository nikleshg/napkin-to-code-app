#!/bin/sh
# Handwriting fonts (SIL OFL) used only to draw training and benchmark sketches.
set -e
base=https://raw.githubusercontent.com/google/fonts/main/ofl
get() { mkdir -p "data/fonts/$1"; curl -fsSL -o "data/fonts/$1/$(basename "$2")" "$base/$2"; }
for f in caveat/Caveat%5Bwght%5D.ttf patrickhand/PatrickHand-Regular.ttf indieflower/IndieFlower-Regular.ttf \
  kalam/Kalam-Regular.ttf architectsdaughter/ArchitectsDaughter-Regular.ttf gochihand/GochiHand-Regular.ttf \
  reeniebeanie/ReenieBeanie.ttf nanumpenscript/NanumPenScript-Regular.ttf handlee/Handlee-Regular.ttf \
  gloriahallelujah/GloriaHallelujah.ttf neucha/Neucha.ttf; do get train "$f"; done
# Never used in training, so the benchmark's handwriting is new to the detector.
for f in shadowsintolight/ShadowsIntoLight.ttf coveredbyyourgrace/CoveredByYourGrace.ttf \
  giveyouglory/GiveYouGlory.ttf; do get bench "$f"; done
