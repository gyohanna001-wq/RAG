"""
PDF chat with citations: Streamlit + Chroma + Ollama.

Setup:
    pip install streamlit chromadb ollama pypdf
    ollama pull llama3.2

Run:
    streamlit run app.py
"""

import chromadb
import ollama
import streamlit as st
from pypdf import PdfReader

# ---------- Settings ----------
DB_PATH = "chroma_db"
COLLECTION_NAME = "pdf_docs"   # new name, because these chunks carry page numbers
LLM_MODEL = "llama3.2"         # must match a name shown by: ollama list
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
N_RESULTS = 3
# ------------------------------


@st.cache_resource
def get_client():
    return chromadb.PersistentClient(path=DB_PATH)


def get_collection():
    # Default Chroma embedder is used for storing AND searching.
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

Question: {question}

Answer:"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response["message"]["content"]

    # Citations come from the stored metadata (not from the LLM), so they are reliable.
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
            with st.spinner("Thinking..."):
                text, citations = answer(question, collection)
            reply = text + ("\n\n" + format_citations(citations) if citations else "")
        except Exception as e:
            reply = (f"Error: {e}\n\nIs Ollama running, and does the model exist? "
                     "Check with: ollama list")
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
