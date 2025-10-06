# ---------- Install dependencies ----------
# !pip install openai atlassian-python-api pinecone PyPDF2 python-docx docx2txt mammoth
# !pip install streamlit pyngrok
# !apt-get install -y antiword > /dev/null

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

# ---------- Load Environment ----------
def force_load_env():
    env_vars = {}
    try:
        with open('.env', 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ[k.strip()] = v.strip()
                    env_vars[k.strip()] = v.strip()
                    if 'KEY' in k or 'TOKEN' in k:
                        print(f"✅ Loaded {k}={v[:8]}...{v[-5:]}")
                    else:
                        print(f"✅ Loaded {k}={v}")
        return env_vars
    except FileNotFoundError:
        print("❌ .env file not found.")
        return {}

print("🔄 Loading .env variables...")
env_vars = force_load_env()

# ---------- Required ENV Vars ----------
def get_env(name):
    v = os.environ.get(name)
    if not v:
        raise ValueError(f"Missing env var: {name}")
    return v

CONFLUENCE_URL = get_env("CONFLUENCE_URL")
CONFLUENCE_EMAIL = get_env("CONFLUENCE_EMAIL")
CONFLUENCE_API_TOKEN = get_env("CONFLUENCE_API_TOKEN")
SPACE_KEY = get_env("CONFLUENCE_SPACE")
PINECONE_API_KEY = get_env("PINECONE_API_KEY")
OPENAI_API_KEY = get_env("OPENAI_API_KEY")

# ---------- Initialize APIs ----------
print("🔄 Initializing APIs...")
confluence = Confluence(url=CONFLUENCE_URL, username=CONFLUENCE_EMAIL, password=CONFLUENCE_API_TOKEN)
print("✅ Confluence connected.")

pc = Pinecone(api_key=PINECONE_API_KEY)
print("✅ Pinecone connected.")

client = OpenAI(api_key=OPENAI_API_KEY)
print("✅ OpenAI connected.")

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
        print(f"✅ PDF extracted: {path}")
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

# ---------- Fetch Confluence Pages ----------
@st.cache_data(show_spinner=False)
def fetch_confluence_docs():
    print("🔄 Fetching Confluence pages...")
    pages = confluence.get_all_pages_from_space(SPACE_KEY, start=0, limit=20, expand="body.storage,attachments")
    docs = []
    for p in pages:
        title = p["title"]
        content = clean_text(p["body"]["storage"]["value"])
        if content:
            docs.append({"title": title, "text": content})
    print(f"✅ {len(docs)} pages fetched.")
    return docs

# ---------- Chunk + Embed + Store ----------
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk) > 50:
            chunks.append(chunk)
    return chunks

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