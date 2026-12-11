"""Streamlit UI for the multimodal e-commerce chatbot."""
import streamlit as st
from PIL import Image
from rag_engine import MultimodalRAG

st.set_page_config(page_title="Multimodal E-commerce Chatbot", page_icon="🛍️", layout="wide")
st.title("🛍️ Multimodal E-commerce Assistant")
st.caption("Ask product questions in text, or upload a product image. Powered by CLIP + FAISS + LLM.")

@st.cache_resource
def load_engine(): return MultimodalRAG()
try:
    rag = load_engine()
except FileNotFoundError as exc:
    st.warning("The product index has not been built yet.")
    st.markdown("Place the Amazon product CSV at `data/amazon_products.csv`, then run:")
    st.code(".venv/bin/python preprocess.py\n.venv/bin/python build_index.py", language="bash")
    st.caption(str(exc))
    st.stop()

if "history" not in st.session_state: st.session_state.history = []

def clear_conversation():
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    k = st.slider("Top-k retrieved products", 1, 10, 5)
    st.button("Clear conversation", on_click=clear_conversation,
        disabled=not st.session_state.history, use_container_width=True)
    st.markdown("---")
    st.markdown("**Example prompts**")
    st.code("What are the features of this product?")
    st.code("Show me a picture of noise-cancelling headphones")
    st.code("Compare these two smart speakers")

col1, col2 = st.columns([2,1])
with col1:
    user_text = st.text_area("Your question", height=100,
        placeholder="e.g. What are the features of the Samsung Galaxy S21?")
with col2:
    uploaded = st.file_uploader("Upload a product image (optional)", type=["png","jpg","jpeg","webp"])
    img = Image.open(uploaded).convert("RGB") if uploaded else None
    if img: st.image(img, caption="Your image", use_column_width=True)

if st.button("Ask", type="primary", use_container_width=True):
    with st.spinner("Thinking..."):
        result = rag.answer(user_text=user_text or None, image=img, k=k)
    st.session_state.history.append((user_text, img, result))

for q, qi, r in reversed(st.session_state.history):
    st.markdown("---")
    cols = st.columns([3,2])
    with cols[0]:
        st.markdown(f"**You ({r['mode']}):** {q or '(image query)'}")
        st.markdown(f"**Assistant:** {r['answer']}")
    with cols[1]:
        st.markdown("**Retrieved products**")
        for _, row in r["hits"].iterrows():
            st.markdown(f"- **{row['Product Name']}**  \n"
                        f"  {row['Brand Name']} · {row['Selling Price']} · score={row['score']:.3f}")
            if row["image_url"]:
                try: st.image(row["image_url"], width=120)
                except: pass
