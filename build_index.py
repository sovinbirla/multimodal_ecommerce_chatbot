"""Generate CLIP embeddings for all products and build a FAISS index."""
import os, numpy as np, pandas as pd, torch, faiss
from pathlib import Path
from PIL import Image
import requests, io
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm

MODEL_ID = "openai/clip-vit-base-patch32"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA = DATA_DIR / "products_clean.parquet"
INDEX_FILE = DATA_DIR / "clip_index.faiss"
META_FILE  = DATA_DIR / "clip_meta.parquet"

device = "cuda" if torch.cuda.is_available() else "cpu"

def encode_text_batch(model, proc, texts):
    inputs = proc(text=texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=77).to(device)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")

def main():
    df = pd.read_parquet(DATA)
    print(f"Loaded {len(df)} products")
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc  = CLIPProcessor.from_pretrained(MODEL_ID)

    texts = df["doc_text"].tolist()
    embs = []
    B = 64
    for i in tqdm(range(0, len(texts), B)):
        embs.append(encode_text_batch(model, proc, texts[i:i+B]))
    embs = np.vstack(embs)
    print("Embeddings:", embs.shape)

    index = faiss.IndexFlatIP(embs.shape[1])   # cosine (vectors are L2-normalised)
    index.add(embs)
    faiss.write_index(index, str(INDEX_FILE))
    df.to_parquet(META_FILE, index=False)
    print(f"Saved index → {INDEX_FILE}")

if __name__ == "__main__":
    main()
