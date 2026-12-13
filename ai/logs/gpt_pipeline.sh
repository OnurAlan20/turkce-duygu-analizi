#!/bin/bash
cd /Users/onuralan/Desktop/turkce-duygu-analizi
for M in gpt-6-luna gpt-6.1-terra gpt-6.2-sol gpt-6.3-astra; do
  for F in "" "--few_shot"; do
    .venv/bin/python llm_eval.py --provider openai --model $M $F --workers 8 > "logs/gpt_${M}${F}.log" 2>&1
    echo "$M $F $? $(date)" >> logs/gpt_pipeline.log
  done
done
echo GPT_DONE >> logs/gpt_pipeline.log
