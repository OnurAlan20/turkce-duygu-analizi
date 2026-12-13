#!/bin/bash
cd /Users/onuralan/Desktop/turkce-duygu-analizi
PY=.venv/bin/python
echo "start $(date)" > logs/pipeline.log
$PY berturk.py > logs/berturk.log 2>&1; echo "berturk $? $(date)" >> logs/pipeline.log
BERT_MODEL=dbmdz/distilbert-base-turkish-cased $PY berturk.py --out results/distilberturk.json --name DistilBERTurk > logs/distilberturk.log 2>&1; echo "distil $? $(date)" >> logs/pipeline.log
$PY deep_lstm.py > logs/bilstm.log 2>&1; echo "lstm $? $(date)" >> logs/pipeline.log
$PY train_app_models.py lr berturk > logs/karma.log 2>&1; echo "karma $? $(date)" >> logs/pipeline.log
echo "GPU_DONE $(date)" >> logs/pipeline.log
