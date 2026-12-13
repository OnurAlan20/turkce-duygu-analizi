#!/bin/bash
# BERTurk deneyini Mac'te (M serisi) çalıştırır.
# Kullanım: Terminal'de bu klasöre gel ve:  bash run_mac.sh
set -e
cd "$(dirname "$0")"
if [ ! -d ../.venv ]; then
  python3 -m venv ../.venv
fi
source ../.venv/bin/activate
pip install -q --upgrade pip
pip install -q torch transformers pandas scikit-learn
echo "== Hızlı deneme (birkaç dakika) =="
python berturk.py --quick
echo "== Tam deney (M2 Pro'da ~20-30 dk) =="
python berturk.py
echo "Sonuç: results/berturk.json"
open results 2>/dev/null || true
