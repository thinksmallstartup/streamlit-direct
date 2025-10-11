import streamlit as st
import os
import time
import requests
import tempfile
from atlassian import Confluence
import pinecone
from openai import OpenAI
import PyPDF2
import docx2txt

# ----------------- Environment Variables -----------------
CONFLUENCE_URL = os.getenv("CONFLUENCE_URL")
CONFLUENCE_EMAIL = os.getenv("CONFLUENCE_EMAIL")
CONFLUENCE_API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN")
CONFLUENCE_SPACE = os.getenv("CONFLUENCE_SPACE")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ----------------- Initialize Confluence -----------------
confluence = Confluence(
    url=CONFLUENCE_URL,
    username=CONFLUENCE_EMAIL,
    password=CONFLUENCE_API_TOKEN
)

# ----------------- Initialize Pinecone -----------------
pinecone.init(api_key=PINECONE_API_KEY, environment="us-west1-gcp")

INDEX_NAME = "confluence-rag-index"
if INDEX_NAME not in pinecone.list_indexes():
    pinecone.create_index(INDEX_NAME, dimension=1536)
index = pinecone.Index(INDEX_NAME)

# ----------------- Initialize OpenAI -----------------
openai = OpenAI(api_key=OPENAI_API_KEY)

# ----------------- Helper Functions -----------------
def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file_path):
    return docx2txt.process(file_path)

def extract_text_from_doc(file_path):
    # Using docx2txt for .doc via conversion (requires LibreOffice if needed)
    return docx2txt.process(file_path)

def fetch_confluence_docs():
    pages = confluence.get_all_pages_from_space(CONFLUENCE_SPACE, limit=500, start=0, expand="body.storage,metadata.labels")
    docs = []
    for page in pages:
        content = ""
        title = page.get("title")
        # Extract page content
        if "body" in page and "storage" in page["body"]:
            content += page["body"]["storage"]["value"]
        
        # Attachments
        attachments = confluence.get_attachments_from_content(page["id"])
        for att in attachments.get("results", []):
            download_link = att["_links"]["download"]
            url = f"{CONFLUENCE_URL}{download_link}"
            file_name = att["title"]
            ext = file_name.split(".")[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp_file:
                resp = requests.get(url, auth=(CONFLUENCE_EMAIL, CONFLUENCE_API_TOKEN))
                tmp_file.write(resp.content)
                tmp_path = tmp_file.name
            try:
                if ext == "pdf":
                    content += extract_text_from_pdf(tmp_path)
                elif ext == "docx":
                    content += extract_text_from_docx(tmp_path)
                elif ext == "doc":
                    content += extract_text_from_doc(tmp_path)
            except Exception as e:
                st.warning(f"Error reading {file_name}: {e}")
        docs.append({"title": title, "text": content})
    return docs

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def embed_text(text):
    resp = openai.embeddings.create(input=text, model="text-embedding-3-small")
    return resp.data[0].embedding

def build_index(docs):
    batch = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            vector = embed_text(chunk)
            batch.append({
                "id": f"{doc['title']}_{i}",
                "values": vector,
                "metadata": {"title": doc["title"], "text": chunk}
            })
        # Upsert in batches
        if len(batch) >= 50:
            index.upsert(vectors=batch)
            batch = []
    if batch:
        index.upsert(vectors=batch)

def query_confluence_rag(question, top_k=5):
    query_emb = embed_text(question)
    res = index.query(vector=query_emb, top_k=top_k, include_metadata=True)
    if not res.matches:
        return "No relevant information found.", []
    answer_text = " ".join([match.metadata["text"] for match in res.matches])
    sources = [match.metadata["title"] for match in res.matches]
    return answer_text, sources

# ----------------- Streamlit App -----------------
st.title("📖 Confluence RAG Chat")

if st.button("🔄 Ingest Confluence Docs"):
    with st.spinner("Fetching and indexing..."):
        docs = fetch_confluence_docs()
        build_index(docs)
    st.success("✅ Ingestion complete!")

question = st.text_input("Ask a question:")
if st.button("Search") and question:
    with st.spinner("Thinking..."):
        try:
            answer, sources = query_confluence_rag(question)
            st.subheader("🤖 Answer:")
            st.write(answer)
            st.subheader("📚 Sources:")
            for src in sources:
                st.write(f"- {src}")
        except Exception as e:
            st.error(f"Error during query: {e}")
