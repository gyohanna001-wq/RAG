import hashlib
import math
import re
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import streamlit as st
from pypdf import PdfReader

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")

# Lightweight pure-Python embedding function (bypasses Chroma's broken ONNX embedder)
class SimpleHashEmbedder(EmbeddingFunction):
    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            words = re.findall(r"[a-z0-9]+", text.lower())
            for w in words:
                idx = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings

@st.cache_resource
def get_collection():
    client = chromadb.Client()
    return client.get_or_create_collection(
        name="pdf_chat",
        embedding_function=SimpleHashEmbedder(),
    )

collection = get_collection()

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("Upload")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Process PDFs"):
        if uploaded_files:
            with st.spinner("Reading PDFs..."):
                docs, ids, metas = [], [], []
                for file in uploaded_files:
                    reader = PdfReader(file)
                    for page_num, page in enumerate(reader.pages, start=1):
                        text = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
                        for i in range(0, len(text), 550):
                            chunk = text[i : i + 600]
                            if chunk:
                                docs.append(chunk)
                                ids.append(f"{file.name}_p{page_num}_{i}")
                                metas.append({"page": page_num, "source": file.name})

                if docs:
                    collection.upsert(documents=docs, ids=ids, metadatas=metas)
                    st.success("PDFs processed!")
                else:
                    st.warning("No readable text found in PDF.")
        else:
            st.warning("Upload a PDF first.")

    st.caption(f"Chunks in database: {collection.count()}")

    if st.button("Clear database"):
        existing = collection.get()["ids"]
        if existing:
            collection.delete(ids=existing)
        st.session_state.messages = []
        st.rerun()

# --- MAIN CHAT ---
st.title("📄 Chat with your PDFs")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your PDFs"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if collection.count() == 0:
            reply = "Please upload and process a PDF first."
        else:
            with st.spinner("Searching PDF..."):
                page_match = re.search(r"pages?\s*(\d+)\s*-\s*(\d+)", prompt.lower())
                if page_match:
                    start_p, end_p = int(page_match.group(1)), int(page_match.group(2))
                    results = collection.get(
                        where={"$and": [{"page": {"$gte": start_p}}, {"page": {"$lte": end_p}}]}
                    )
                    docs = results["documents"][:4]
                    metas = results["metadatas"][:4]
                else:
                    results = collection.query(
                        query_texts=[prompt],
                        n_results=min(3, collection.count()),
                    )
                    docs = results["documents"][0]
                    metas = results["metadatas"][0]

                if not docs:
                    reply = "I couldn't find matching content on those pages."
                else:
                    formatted_answers = []
                    for doc, meta in zip(docs, metas):
                        formatted_answers.append(f"**[Page {meta['page']} — {meta['source']}]**\n{doc}")
                    reply = "Here is what I found in your PDF:\n\n" + "\n\n---\n\n".join(formatted_answers)

        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
