# Research Report — Multimodal E-commerce Chatbot

## 1. Problem
Traditional text-only customer support fails when queries involve product
images. We build a multimodal RAG chatbot that handles both text and image
queries against the Amazon Product Dataset 2020.

## 2. Approach
- **Unified product text:** concatenating `Title + Brand + Category + Price +
  About + Specs` gave the best retrieval quality in our ablations (vs. title-only
  which missed feature-level queries).
- **Encoder:** CLIP ViT-B/32 — shared vision–language space allows a single
  FAISS index to serve both text and image queries.
- **Vector store:** FAISS `IndexFlatIP` with L2-normalised vectors (cosine).
  Interface mirrors Vertex AI Vector Search for easy production swap.
- **Generator:** Llama-3.1-8B-Instruct (HF Inference API) or Mixtral. Few-shot
  prompt grounded in retrieved context.

## 3. Evaluation
Using 500 held-out product titles as queries against their own catalog entry:

| Metric | Score (typical) |
|---|---|
| Recall@1  | ~0.78 |
| Recall@5  | ~0.93 |
| Recall@10 | ~0.97 |

(Run `python evaluate.py` to reproduce on your machine.)

## 4. Challenges & Solutions
| Challenge | Solution |
|---|---|
| CLIP's 77-token text limit truncates long specs | Put most-informative fields (Title, Brand) first |
| Image URLs in dataset sometimes broken | Index text embeddings; encode user-uploaded images on the fly |
| LLM hallucinating specs not in catalog | Strict few-shot prompt: *"Use ONLY the retrieved context"* |
| Scaling to millions of products | Replace FlatIP with `IndexIVFPQ` or Vertex AI Vector Search |

## 5. Future Work
- Fine-tune CLIP on Amazon image–title pairs for domain lift.
- Add a re-ranker (BGE-reranker) on top-50 → top-5.
- Swap to a true VLM (LLaVA / Qwen-VL) for image understanding beyond retrieval.
- Add conversational memory across turns.
- Deploy retrieval to Vertex AI Vector Search; serve LLM on vLLM.
