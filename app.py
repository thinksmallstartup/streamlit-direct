import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from PyPDF2 import PdfReader
import docx2txt
import requests
from io import BytesIO

# ---------------- Load environment variables ----------------
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")

if not openai_api_key or not pinecone_api_key:
    st.error("Please set OPENAI_API_KEY and PINECONE_API_KEY in your environment.")
    st.stop()

# ---------------- Initialize OpenAI ----------------
client = OpenAI(api_key=openai_api_key)

# ---------------- Initialize Pinecone (serverless) ----------------
pc = Pinecone(api_key=pinecone_api_key)
INDEX_NAME = "confluence-rag-index"

# Create a serverless index if it doesn't exist
if INDEX_NAME not in [idx.name for idx in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,       # embedding size for text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

# ---------------- Helper Functions ----------------
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip()

def extract_text_from_docx(uploaded_file):
    with open("temp.docx", "wb") as f:
        f.write(uploaded_file.read())
    text = docx2txt.process("temp.docx")
    os.remove("temp.docx")
    return text.strip()

def get_embeddings(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def store_text_in_pinecone(text, source):
    if not text:
        return
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    vectors = []
    for i, chunk in enumerate(chunks):
        emb = get_embeddings(chunk)
        vectors.append({"id": f"{source}_{i}", "values": emb, "metadata": {"source": source, "text": chunk}})
    index.upsert(vectors=vectors)

def query_pinecone(query_text):
    query_emb = get_embeddings(query_text)
    results = index.query(vector=query_emb, top_k=3, include_metadata=True)
    return [m["metadata"]["text"] for m in results["matches"]]

# ---------------- Streamlit UI ----------------
st.title("📘 Confluence RAG with Pinecone & OpenAI")
st.markdown("Upload files or ask questions — your data stays in Pinecone (serverless).")

uploaded_file = st.file_uploader("Upload a PDF, DOCX, or text file", type=["pdf", "docx", "txt"])

if uploaded_file:
    with st.spinner("Extracting and embedding content..."):
        if uploaded_file.type == "application/pdf":
            text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            text = extract_text_from_docx(uploaded_file)
        else:
            text = uploaded_file.read().decode("utf-8")
        store_text_in_pinecone(text, uploaded_file.name)
    st.success("✅ File processed and stored in Pinecone!")

st.divider()

query = st.text_input("Ask a question about your uploaded documents:")
if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching..."):
            matches = query_pinecone(query)
            context = "\n\n".join(matches)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers using the provided context."},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
                ]
            )
            st.subheader("🧠 Answer")
            st.write(response.choices[0].message.content)
