# ---------- Imports ----------
import streamlit as st
import os
import re
import requests
import tempfile
import subprocess
import torch
from atlassian import Confluence
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
import PyPDF2
import docx2txt
import mammoth

# ---------- Check GPU ----------
print("🔍 Checking GPU availability...")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"✅ GPU Available: {gpu_name}")
    print(f"✅ GPU Memory: {gpu_memory:.1f}GB")
else:
    print("❌ No GPU available - running on CPU.")

# ---------- Load Secrets ----------
CONFLUENCE_URL = st.secrets["CONFLUENCE_URL"]
CONFLUENCE_EMAIL = st.secrets["CONFLUENCE_EMAIL"]
CONFLUENCE_API_TOKEN = st.secrets["CONFLUENCE_API_TOKEN"]
SPACE_KEY = st.secrets["CONFLUENCE_SPACE"]
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

# ---------- Initialize APIs ----------
print("🔄 Initializing APIs...")
confluence = Confluence(url=CONFLUENCE_URL, username=CONFLUENCE_EMAIL, password=CONFLUENCE_API_TOKEN)
pc = Pinecone(api_key=PINECONE_API_KEY)
client = OpenAI(api_key=OPENAI_API_KEY)
print("✅ APIs initialized.")

# ---------- Pinecone Index ----------
index_name = "confluence-rag"
if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(index_name)
print(f"✅ Using Pinecone index: {index_name}")

# ---------- Helper Functions ----------
def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_text_from_pdf(path):
    text = ""
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for p in reader.pages:
                text += p.extract_text() or ""
    except Exception as e:
        print(f"❌ PDF error: {e}")
    return text

def extract_text_from_docx(path):
    try:
        return docx2txt.process(path)
    except Exception as e:
        print(f"❌ DOCX error: {e}")
        return ""

def extract_text_from_doc(path):
    try:
        result = subprocess.run(["antiword", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.stdout.decode("utf-8", errors="ignore") if result.returncode == 0 else ""
    except Exception as e:
        print(f"❌ DOC error: {e}")
        return ""

def embed_text(text):
    resp = client.embeddings.create(input=text, model="text-embedding-3-small")
    return resp.data[0].embedding

def ask_llm(prompt, system_prompt="You are a helpful assistant."):
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
    return resp.choices[0].message.content

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk) > 50:
            chunks.append(chunk)
    return chunks

# ---------- Fetch Confluence Pages & Attachments ----------
@st.cache_data(show_spinner=False)
def fetch_confluence_docs():
    print("🔄 Fetching Confluence pages and attachments...")
    pages = confluence.get_all_pages_from_space(
        SPACE_KEY, start=0, limit=50, expand="body.storage,attachments"
    )
    docs = []

    for p in pages:
        title = p["title"]
        content = clean_text(p["body"]["storage"]["value"])

        # Fetch attachments
        attachments = confluence.get_attachments_from_content(p["id"])
        for att in attachments.get("results", []):
            filename = att["title"]
            media_type = att["metadata"]["mediaType"]

            download_url = CONFLUENCE_URL + att["_links"]["download"]
            try:
                r = requests.get(download_url, auth=(CONFLUENCE_EMAIL, CONFLUENCE_API_TOKEN))
                temp_file = tempfile.NamedTemporaryFile(delete=False)
                temp_file.write(r.content)
                temp_file.close()

                if media_type == "application/pdf":
                    content += "\n\n" + extract_text_from_pdf(temp_file.name)
                elif filename.endswith(".docx"):
                    content += "\n\n" + extract_text_from_docx(temp_file.name)
                elif filename.endswith(".doc"):
                    content += "\n\n" + extract_text_from_doc(temp_file.name)

            except Exception as e:
                print(f"❌ Failed to fetch attachment {filename}: {e}")

        if content.strip():
            docs.append({"title": title, "text": content})

    print(f"✅ {len(docs)} pages (including attachments) fetched.")
    return docs

# ---------- Build Index ----------
def build_index(docs):
    print("🔄 Embedding and upserting to Pinecone...")
    index.delete(delete_all=True)
    batch = []
    for i, doc in enumerate(docs):
        chunks = chunk_text(doc["text"])
        for j, ch in enumerate(chunks):
            emb = embed_text(ch)
            batch.append({
                "id": f"{i}-{j}",
                "values": emb,
                "metadata": {"title": doc["title"], "text": ch}
            })
    if batch:
        index.upsert(vectors=batch)
    print("✅ Index built successfully.")

# ---------- Query ----------
def query_confluence_rag(question, top_k=5):
    try:
        query_emb = embed_text(question)
        res = index.query(vector=query_emb, top_k=top_k, include_metadata=True)
        if not res.matches:
            return "No relevant information found.", []

        contexts = [m.metadata["text"] for m in res.matches]
        context_text = "\n\n".join(contexts)[:3000]
        prompt = f"Answer the question based only on the context below.\n\nContext:\n{context_text}\n\nQuestion: {question}\nAnswer:"
        answer = ask_llm(prompt)
        sources = [{"title": m.metadata["title"], "score": m.score} for m in res.matches]
        return answer, sources
    except Exception as e:
        print(f"❌ Error during query: {e}")
        return str(e), []

# ---------- STREAMLIT UI ----------
st.title("📄 Confluence RAG Chatbot")
st.write("Ingest Confluence pages and attachments, index into Pinecone, and query with OpenAI GPT.")

if st.button("🔄 Ingest Confluence Docs"):
    with st.spinner("Fetching and indexing..."):
        docs = fetch_confluence_docs()
        build_index(docs)
    st.success("✅ Ingestion complete!")

question = st.text_input("Ask a question:")
if st.button("Search") and question:
    with st.spinner("Thinking..."):
        answer, sources = query_confluence_rag(question)
    st.subheader("🤖 Answer:")
    st.write(answer)

    if sources:
        st.subheader("📚 Sources:")
        for s in sources:
            st.write(f"- **{s['title']}** (score {s['score']:.3f})")
