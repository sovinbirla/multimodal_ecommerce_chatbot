# Multimodal Conversational AI for E-commerce

A vision–language RAG chatbot built on the **Amazon Product Dataset 2020**.
Supports **text queries**, **image uploads**, and **product image requests**.

## Architecture
1. **Preprocessing** (`preprocess.py`) — cleans the Amazon CSV and builds a unified
   product description from `Product Name`, `Brand`, `Category`, `Selling Price`,
   `About Product`, and `Product Specification`.
2. **Embeddings** (`build_index.py`) — uses **CLIP (ViT-B/32)** to encode product
   text (and optionally the product image) into a shared 512-d space, then builds
   a **FAISS** cosine-similarity index. For production, swap FAISS for
   **Google Vertex AI Vector Search** (interface is identical).
3. **RAG engine** (`rag_engine.py`) — retrieves top-k products for either a text
   or image query and calls an **open-source LLM** (Llama-3.1 / Mixtral via
   Hugging Face Inference API, or any OpenAI-compatible endpoint) with a
   few-shot prompt.
4. **UI** (`app.py`) — Streamlit chat with text box + image uploader.
5. **Evaluation** (`evaluate.py`) — Recall@1, Recall@5, Recall@10.

## Setup
```bash
pip install -r requirements.txt

# 1. Download the dataset from Kaggle:
#    https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020
#    Place `marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv`
#    into ./data/amazon_products.csv

# 2. Preprocess + build FAISS index
python preprocess.py
python build_index.py

# 3. Set your LLM key (choose one)
export HF_API_TOKEN=hf_xxx           # for Llama-3.1 / Mixtral via HF Inference
# or
export OPENAI_API_KEY=sk-xxx         # any OpenAI-compatible endpoint

# 4. Run the chatbot
streamlit run app.py
```

## Files
- `preprocess.py` — data cleaning & unified text builder
- `build_index.py` — CLIP embeddings → FAISS
- `rag_engine.py` — retrieval + LLM generation
- `app.py` — Streamlit UI
- `evaluate.py` — Recall@k metrics
- `REPORT.md` — research report
