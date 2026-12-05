#!/bin/bash
set -e
~/venv/bin/pip install -q rank_bm25 openai
export HF_HOME=$HOME/hf
~/venv/bin/python - <<'PY'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
m = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
AutoTokenizer.from_pretrained(m)
AutoModelForSequenceClassification.from_pretrained(m)
print("tinybert cached")
PY
