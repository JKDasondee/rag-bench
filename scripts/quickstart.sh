#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e .
cp -n .env.example .env || true

ragbench fetch "retrieval augmented generation" --n 5
ragbench ask "What is retrieval-augmented generation?" --retriever hybrid --provider openai
ragbench bench scripts/questions.example.json scripts/configs.example.json \
  --judge openai --report reports/latest.md \
  --corpus-desc "5 arxiv papers on RAG"
