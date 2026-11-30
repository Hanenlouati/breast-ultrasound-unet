#!/usr/bin/env bash
# Download the BUS-BRA dataset (CC BY 4.0) from Zenodo into data/raw/BUSBRA (~134 MB).
set -euo pipefail
mkdir -p data/raw
cd data/raw
curl -L -o BUSBRA.zip "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
echo "1f8b2be6476d58fc97bfb5e5a1ea9bab  BUSBRA.zip" | md5sum -c - 2>/dev/null || [ "$(md5 -q BUSBRA.zip)" = "1f8b2be6476d58fc97bfb5e5a1ea9bab" ]
unzip -q BUSBRA.zip
rm BUSBRA.zip
echo "Done: data/raw/BUSBRA"
