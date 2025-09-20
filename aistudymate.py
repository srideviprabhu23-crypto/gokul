import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# -----------------------------
# Load Models
# -----------------------------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
qa_pipeline = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.1")

# -----------------------------
# PDF Text Extractor
# -----------------------------
def extract_text_from_pdf(file):
    text = ""
    doc = fitz.open(stream=file.read(), filetype="pdf")
    for page in doc:
        text += page.get_text("text")
    return text

# -----------------------------
# Chunk Text
# -----------------------------
def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# -----------------------------
# Build FAISS Index
# -----------------------------
def build_faiss_index(chunks):
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

# -----------------------------
# Retrieve Relevant Chunks
# -----------------------------
def retrieve_chunks(query, chunks, index, embeddings, k=3):
    query_vec = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, k)
    return [chunks[i] for i in I[0]]

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📘 StudyMate: PDF Q&A for Students")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    chunks = chunk_text(text)
    index, embeddings = build_faiss_index(chunks)

    st.success("PDF processed! Ask your questions below 👇")

    query = st.text_input("Ask a question:")
    if query:
        retrieved = retrieve_chunks(query, chunks, index, embeddings)
        context = " ".join(retrieved)
        prompt = f"Answer the question using the context below:\n\nContext: {context}\n\nQuestion: {query}\nAnswer:"
        answer = qa_pipeline(prompt, max_new_tokens=200)[0]["generated_text"]
        st.write("### Answer:")
        st.write(answer)
