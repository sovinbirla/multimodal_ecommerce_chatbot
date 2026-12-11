"""Retrieval + LLM generation for the multimodal chatbot."""
import os, io, requests, numpy as np, pandas as pd, torch, faiss
from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
DATA_DIR = Path(__file__).resolve().parent / "data"
INDEX_FILE = DATA_DIR / "clip_index.faiss"
META_FILE  = DATA_DIR / "clip_meta.parquet"

class MultimodalRAG:
    def __init__(self):
        missing = [str(path) for path in (INDEX_FILE, META_FILE) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing product index files: " + ", ".join(missing)
                + ". Run preprocess.py and build_index.py first."
            )
        self.index = faiss.read_index(str(INDEX_FILE))
        self.meta = pd.read_parquet(META_FILE)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(self.device).eval()
        self.proc  = CLIPProcessor.from_pretrained(MODEL_ID)

    # ---------- encoders ----------
    def encode_text(self, text):
        inp = self.proc(text=[text], return_tensors="pt", padding=True,
                        truncation=True, max_length=77).to(self.device)
        with torch.no_grad():
            f = self.model.get_text_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
        f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype("float32")

    def encode_image(self, pil_img):
        inp = self.proc(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            f = self.model.get_image_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
        f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype("float32")

    # ---------- retrieval ----------
    def retrieve(self, query_vec, k=5):
        D, I = self.index.search(query_vec, k)
        hits = self.meta.iloc[I[0]].copy()
        hits["score"] = D[0]
        return hits

    # ---------- LLM ----------
    def _llm(self, prompt):
        """Call Llama-3.1 / Mixtral via HF Inference, or OpenAI-compatible endpoint."""
        hf = os.getenv("HF_API_TOKEN")
        if hf:
            url = "https://api-inference.huggingface.co/models/meta-llama/Meta-Llama-3.1-8B-Instruct"
            r = requests.post(url,
                headers={"Authorization": f"Bearer {hf}"},
                json={"inputs": prompt, "parameters":{"max_new_tokens":400,"temperature":0.2}})
            if r.status_code == 200:
                out = r.json()
                if isinstance(out, list): return out[0].get("generated_text", "")[-2000:]
                return str(out)
            return f"[LLM error {r.status_code}] {r.text[:200]}"
        oai = os.getenv("OPENAI_API_KEY")
        if oai:
            from openai import OpenAI
            client = OpenAI(api_key=oai)
            resp = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),
                messages=[{"role":"user","content":prompt}],
                temperature=0.2)
            return resp.choices[0].message.content
        return "[No LLM key set — showing retrieved context only]"

    # ---------- prompt ----------
    FEWSHOT = """You are a helpful e-commerce assistant. Use ONLY the retrieved product
context to answer. If the user uploaded an image, the top retrieved product IS the
item in the image. Be concise and factual.

Example:
Context: Title: KitchenAid Artisan Stand Mixer | Brand: KitchenAid | About: 5-qt tilt-head mixer...
Q: What is this product and how is it used?
A: This is a KitchenAid Artisan Stand Mixer, used for mixing, kneading, and whipping ingredients. Ideal for baking.
"""

    def answer(self, user_text=None, image=None, k=5):
        if image is not None:
            qv = self.encode_image(image)
            mode = "image"
        else:
            qv = self.encode_text(user_text or "")
            mode = "text"
        hits = self.retrieve(qv, k=k)
        context = "\n\n".join(f"[{i+1}] {row.doc_text}" for i,row in hits.reset_index().iterrows())
        q = user_text or "Identify the product in this image and describe its usage."
        prompt = f"{self.FEWSHOT}\n\nContext:\n{context}\n\nQ: {q}\nA:"
        return {
            "mode": mode,
            "answer": self._llm(prompt),
            "hits": hits[["product_id","Product Name","Brand Name","Selling Price","image_url","score"]],
        }
