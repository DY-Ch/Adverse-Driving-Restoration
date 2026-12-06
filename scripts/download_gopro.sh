#!/usr/bin/env bash
# Download the GoPro deblurring dataset (Nah et al., CVPR 2017), ~8.9 GB zip, only needed to
# train WG-NAFNet. Result: data/GOPRO_Large/{train,test}/<sequence>/{blur,sharp}/*.png
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
[ -d data/GOPRO_Large/test ] && { echo "data/GOPRO_Large already present"; exit 0; }
curl -L --fail -C - -o data/GOPRO_Large.zip "https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip"
unzip -n -q data/GOPRO_Large.zip -d data/GOPRO_Large/
if [ ! -d data/GOPRO_Large/test ] && [ -d data/GOPRO_Large/GOPRO_Large/test ]; then
  mv data/GOPRO_Large/GOPRO_Large/* data/GOPRO_Large/ && rmdir data/GOPRO_Large/GOPRO_Large
fi
echo "done (you can delete data/GOPRO_Large.zip)"
