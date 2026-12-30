"""
PDF chat with citations: Streamlit + Chroma + Local Transformers (No API key needed).
"""

import chromadb
import streamlit as st
from pypdf import PdfReader
from transformers import pipeline

# ---------- Settings ----------
COLLECTION_NAME = "pdf_docs"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
N_RESULTS = 3
# ------------------------------


@st.cache_resource
def get_client():
    return chromadb.Client()


@st.cache_resource
def get_llm():
    # Downloads and caches the small model directly on Streamlit Cloud's CPU
    return pipeline(
        "text-generation",
        model=LLM_MODEL,
        device=-1,
    )


def get_collection():
    return get_client().get_or_create_collection(COLLECTION_NAME)


def chunk_text(text, size, overlap):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def index_pdf(uploaded_file, collection):
    """Read each page, chunk it, and store chunks with filename + page number."""
    reader = PdfReader(uploaded_file)
    ids, docs, metas = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            ids.append(f"{uploaded_file.name}-p{page_num}-c{i}")
            docs.append(chunk)
            metas.append({"source": uploaded_file.name, "page": page_num})
    if docs:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(docs), len(reader.pages)


def answer(question, collection):
    results = collection.query(query_texts=[question], n_results=N_RESULTS)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    if not chunks:
        return "No documents have been indexed yet.", []

    context = "\n\n---\n\n".join(
        f"[{m['source']}, page {m['page']}]\n{c}" for c, m in zip(chunks, metas)
    )
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""

    generator = get_llm()
    messages = [{"role": "user", "content": prompt}]
    output = generator(messages, max_new_tokens=300, do_sample=False)
    text = output[0]["generated_text"][-1]["content"].strip()

    if "i don't know" in text.lower():
        return text, []
    citations = sorted({(m["source"], m["page"]) for m in metas})
    return text, citations


def format_citations(citations):
    return "**Sources:** " + "; ".join(f"{name}, page {page}" for name, page in citations)


# ---------------- UI ----------------
st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
st.title("📄 Chat with your PDFs")

collection = get_collection()

with st.sidebar:
    st.header("Upload")
    files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Process PDFs", disabled=not files):
        with st.spinner("Reading and indexing..."):
            for f in files:
                n_chunks, n_pages = index_pdf(f, collection)
                if n_chunks == 0:
                    st.warning(f"{f.name}: no text found (scanned PDF?).")
                else:
                    st.success(f"{f.name}: {n_chunks} chunks from {n_pages} pages.")

    st.caption(f"Chunks in database: {collection.count()}")

    if st.button("Clear database"):
        get_client().delete_collection(COLLECTION_NAME)
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDFs")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking (first question takes ~30s to load the model)..."):
                text, citations = answer(question, collection)
            reply = text + ("\n\n" + format_citations(citations) if citations else "")
        except Exception as e:
            reply = f"Error: {e}"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
