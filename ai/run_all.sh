#!/bin/bash
# Tüm deneyleri sırayla çalıştırır (Apple M2 Pro'da yaklaşık 1,5-2 saat).
#
# Kullanım:  bash ai/run_all.sh            ücretsiz deneyler (yerel modeller)
#            bash ai/run_all.sh --api      ayrıca ücretli API modelleri (ai/.env'de anahtar gerekir)
#
# Yerel LLM adımı için Ollama kurulu ve çalışır olmalıdır (ollama pull qwen2.5:7b llama3.2:3b).
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
mkdir -p logs

$PY prepare_data.py                                > logs/prepare_data.log 2>&1   # veri kümeleri → data/
$PY classical.py                                   > logs/classical.log 2>&1      # klasik ML
$PY berturk.py                                     > logs/berturk.log 2>&1        # BERTurk
BERT_MODEL=dbmdz/distilbert-base-turkish-cased $PY berturk.py --out results/distilberturk.json --name DistilBERTurk \
                                                   > logs/distilberturk.log 2>&1  # DistilBERTurk
$PY deep_lstm.py                                   > logs/bilstm.log 2>&1         # BiLSTM
$PY train_app_models.py lr berturk                 > logs/karma.log 2>&1          # karma eğitim + uygulama modelleri
$PY error_analysis.py                              > logs/error_analysis.log 2>&1 # hata analizi

for M in qwen2.5:7b llama3.2:3b; do                                               # yerel LLM'ler (ücretsiz)
  $PY llm_eval.py --provider ollama --model $M            > "logs/llm_${M}_zs.log" 2>&1
  $PY llm_eval.py --provider ollama --model $M --few_shot > "logs/llm_${M}_fs.log" 2>&1
done

if [ "$1" == "--api" ]; then                                                      # ücretli API modelleri
  # Tahmini toplam maliyet: ~5 $ (4 GPT-6 modeli × 2 kurulum × 900 örnek; ayrıntı README'de)
  for M in gpt-6-luna gpt-6.1-terra gpt-6.2-sol gpt-6.3-astra; do
    $PY llm_eval.py --provider openai --model $M --workers 8            > "logs/gpt_${M}_zs.log" 2>&1
    $PY llm_eval.py --provider openai --model $M --workers 8 --few_shot > "logs/gpt_${M}_fs.log" 2>&1
  done
fi

$PY make_report.py                                                                # şekiller, tablolar, arayüz verisi
echo "Tamamlandı. Sonuçlar: ai/results/, şekiller ve tablolar: ai/outputs/"
