"""Clean the Amazon Product Dataset 2020 and build unified product text."""
import pandas as pd, os, re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW = DATA_DIR / "amazon_products.csv"
OUT = DATA_DIR / "products_clean.parquet"

def clean(txt):
    if not isinstance(txt, str): return ""
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt.replace("|", ", ")

def build_text(row):
    parts = []
    if row.get("Product Name"):      parts.append(f"Title: {row['Product Name']}")
    if row.get("Brand Name"):        parts.append(f"Brand: {row['Brand Name']}")
    if row.get("Category"):          parts.append(f"Category: {row['Category']}")
    if row.get("Selling Price"):     parts.append(f"Price: {row['Selling Price']}")
    if row.get("About Product"):     parts.append(f"About: {row['About Product']}")
    if row.get("Product Specification"): parts.append(f"Specs: {row['Product Specification']}")
    return " | ".join(parts)

def main():
    df = pd.read_csv(RAW)
    # Normalise column names (dataset uses human-readable headers)
    df.columns = [c.strip() for c in df.columns]
    text_cols = ["Product Name","Brand Name","Category","Selling Price",
                 "About Product","Product Specification","Image"]
    for c in text_cols:
        if c in df.columns: df[c] = df[c].map(clean)

    df = df.dropna(subset=["Product Name"]).drop_duplicates("Product Name")
    df["doc_text"] = df.apply(build_text, axis=1)
    # First image URL only
    df["image_url"] = df.get("Image","").fillna("").map(lambda s: s.split(",")[0].strip() if s else "")
    df = df.reset_index(drop=True)
    df["product_id"] = df.index.astype(str)

    DATA_DIR.mkdir(exist_ok=True)
    df[["product_id","Product Name","Brand Name","Category","Selling Price",
        "doc_text","image_url"]].to_parquet(OUT, index=False)
    print(f"Saved {len(df)} products → {OUT}")

if __name__ == "__main__":
    main()
