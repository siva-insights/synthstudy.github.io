#!/bin/bash
set -e

cd "$(dirname "$0")"

# Build inside a clean, isolated virtual environment so PyInstaller's
# --collect-all flags only see this project's actual dependencies, not
# whatever else happens to be installed globally on this machine.
rm -rf build-venv
python3 -m venv build-venv
source build-venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

rm -rf build
rm -rf dist
rm -f *.spec

python write_build_info.py

# MACOS_SIGN_IDENTITY (e.g. "Developer ID Application: Name (TEAMID)") signs the app and everything inside it for
# notarization (notarize_mac.sh). Without it the app is unsigned, as before.
SIGN_ARGS=()
if [ -n "$MACOS_SIGN_IDENTITY" ]; then
  SIGN_ARGS=(--codesign-identity "$MACOS_SIGN_IDENTITY" --osx-entitlements-file entitlements.plist
             --osx-bundle-identifier io.github.siva-insights.olsedg-helper)
fi

pyinstaller \
  "${SIGN_ARGS[@]}" \
  --windowed \
  --name "OLSEDG Helper" \
  --hidden-import=tkinter \
  --hidden-import=datasets \
  --hidden-import=pandas \
  --hidden-import=openpyxl \
  --hidden-import=docx \
  --hidden-import=requests \
  --hidden-import=build_info \
  --collect-all datasets \
  --collect-all pandas \
  --collect-all openpyxl \
  --collect-all pyarrow \
  --collect-all PIL \
  --exclude-module torch \
  --exclude-module torchvision \
  --exclude-module torchaudio \
  --exclude-module tensorflow \
  --exclude-module jax \
  --exclude-module PyQt5 \
  --exclude-module PySide2 \
  --exclude-module PySide6 \
  --exclude-module botocore \
  --exclude-module boto3 \
  --exclude-module s3fs \
  --exclude-module polars \
  --exclude-module scipy \
  --exclude-module sklearn \
  --exclude-module skimage \
  --exclude-module selenium \
  --exclude-module playwright \
  --exclude-module notebook \
  --exclude-module jupyterlab \
  --exclude-module jupyter \
  --exclude-module ipykernel \
  --exclude-module matplotlib \
  --exclude-module astropy \
  --exclude-module bokeh \
  --exclude-module panel \
  --exclude-module dask \
  --exclude-module distributed \
  --exclude-module transformers \
  app.py

deactivate

echo "Done. Mac app created at: dist/OLSEDG Helper.app"
