"""Evaluate retrieval with Recall@1 / @5 / @10 using title-as-query."""
import numpy as np, pandas as pd, faiss, torch, random
from transformers import CLIPModel, CLIPProcessor

INDEX_FILE = "data/clip_index.faiss"
META_FILE  = "data/clip_meta.parquet"
MODEL_ID   = "openai/clip-vit-base-patch32"
N_SAMPLES  = 500

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc  = CLIPProcessor.from_pretrained(MODEL_ID)
    index = faiss.read_index(INDEX_FILE)
    meta  = pd.read_parquet(META_FILE).reset_index(drop=True)

    random.seed(0)
    sample_ids = random.sample(range(len(meta)), min(N_SAMPLES, len(meta)))
    queries = [meta.iloc[i]["Product Name"] for i in sample_ids]

    hits_at = {1:0, 5:0, 10:0}
    B = 64
    for i in range(0, len(queries), B):
        batch = queries[i:i+B]
        inp = proc(text=batch, return_tensors="pt", padding=True,
                   truncation=True, max_length=77).to(device)
        with torch.no_grad():
            f = model.get_text_features(**inp)
        f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype("float32")
        D, I = index.search(f, 10)
        for j, true_id in enumerate(sample_ids[i:i+B]):
            retrieved = I[j].tolist()
            for k in hits_at:
                if true_id in retrieved[:k]:
                    hits_at[k] += 1

    n = len(queries)
    print(f"Evaluated {n} queries")
    for k,v in hits_at.items():
        print(f"Recall@{k}: {v/n:.3f}")

if __name__ == "__main__":
    main()
