# Fine Tuning an LLM for E-Commerce Q&A Summarization
Generic LLMs are good at open-domain Q&A, but they struggle with e-commerce-specific tasks like:

* Summarizing customer reviews

* Answering product-related questions

* Comparing products

* Generating personalized recommendations

This project fine-tunes an open-source LLM on e-commerce data (product descriptions, reviews, FAQs) to create a domain-adapted assistant.

## Features

* Instruction‑tuning on product Q&A, comparisons, and review summarization

* QLoRA/LoRA parameter‑efficient fine‑tuning (4‑bit via bitsandbytes)

* Reproducible training with Hugging Face transformers + datasets

* Evaluation with Rouge‑L, BLEU, and perplexity

* Inference server with FastAPI + Streamlit chat UI

* Dockerized for one‑command deployment (CPU/GPU)

## Repository Structure

```
ecommerce-llm-finetuning/
├─ data/
│  ├─ raw/                 # raw reviews, product descriptions, FAQs
│  └─ processed/           # train.jsonl / val.jsonl / test.jsonl (instruction format)
├─ notebooks/
│  ├─ 01_preprocessing.ipynb
│  ├─ 02_finetune_lora.ipynb
│  └─ 03_evaluation.ipynb
├─ src/
│  ├─ utils/
│  │  └─ data_prep.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ inference.py
├─ app/
│  ├─ backend.py           # FastAPI server
│  └─ frontend.py          # Streamlit chat UI
├─ requirements.txt
├─ Dockerfile
├─ Makefile
└─ README.md (this file)

```


