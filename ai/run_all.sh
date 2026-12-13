#!/bin/bash
# Tüm deneyleri sırayla çalıştırır (M2 Pro'da toplam ~1,5-2 saat). Kullanım: bash run_all.sh
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python   # sanal ortam proje kökünde
mkdir -p logs
$PY classical.py                                   > logs/classical.log 2>&1   # klasik ML (~3 dk)
$PY berturk.py                                     > logs/berturk.log 2>&1     # BERTurk (~30 dk)
BERT_MODEL=dbmdz/distilbert-base-turkish-cased $PY berturk.py --out results/distilberturk.json --name DistilBERTurk \
                                                   > logs/distilberturk.log 2>&1
$PY deep_lstm.py                                   > logs/bilstm.log 2>&1      # BiLSTM
$PY train_app_models.py lr berturk                 > logs/karma.log 2>&1       # uygulama modelleri
for M in qwen2.5:7b llama3.2:3b; do                                            # yerel LLM'ler (Ollama)
  $PY llm_eval.py --provider ollama --model $M              > "logs/llm_${M}_zs.log" 2>&1
  $PY llm_eval.py --provider ollama --model $M --few_shot   > "logs/llm_${M}_fs.log" 2>&1
done
# API anahtarı varsa: Claude
if grep -q ANTHROPIC_API_KEY .env 2>/dev/null; then
  for M in claude-haiku-5-5 claude-sonnet-5-5; do
    $PY llm_eval.py --provider anthropic --model $M --few_shot > "logs/llm_${M}.log" 2>&1
  done
fi
$PY make_report.py --makale "../../turkce-duygu-analizi önemli şeyler/makale"   # şekiller + tablolar
echo "Bitti."
