#!/bin/bash
cd /Users/onuralan/Desktop/turkce-duygu-analizi
PY=.venv/bin/python
until grep -q GPU_DONE logs/pipeline.log; do sleep 15; done
BERT_MODEL=dbmdz/distilbert-base-turkish-cased $PY berturk.py --out results/distilberturk.json --name DistilBERTurk > logs/distilberturk.log 2>&1; echo "distil2 $? $(date)" >> logs/pipeline.log
for M in qwen2.5:7b llama3.2:3b; do
  $PY llm_eval.py --provider ollama --model $M > "logs/llm_${M}_zs.log" 2>&1; echo "llm $M zs $? $(date)" >> logs/pipeline.log
  $PY llm_eval.py --provider ollama --model $M --few_shot > "logs/llm_${M}_fs.log" 2>&1; echo "llm $M fs $? $(date)" >> logs/pipeline.log
  ollama stop $M
done
echo "ALL_DONE $(date)" >> logs/pipeline.log
