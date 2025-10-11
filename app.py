import streamlit as st
from openai import OpenAI
from pinecone import Pinecone
import os
import time

# ---------- Load Secrets ----------
CONFLUENCE_URL = st.secrets["CONFLUENCE_URL"]
CONFLUENCE_EMAIL = st.secrets["CONFLUENCE_EMAIL"]
CONFLUENCE_API_TOKEN = st.secrets["CONFLUENCE_API_TOKEN"]
CONFLUENCE_SPACE = st.secrets["CONFLUENCE_SPACE"]
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
HUGGINGFACE_API_TOKEN = st.secrets["HUGGINGFACE_API_TOKEN"]
NGROK_AUTH_TOKEN = st.secrets["NGROK_AUTH_TOKEN"]
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

# ---------- Initialize Clients ----------
client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

st.set_page_config(page_title="Confluence Knowledge Assistant", page_icon="📘", layout="wide")

st.title("📘 Confluence Knowledge Assistant")
st.caption("Ask questions from your Confluence space using RAG (Retrieval-Augmented Generation).")

# ---------- Pinecone Index ----------
index_name = "confluence-rag-index"
if index_name not in [idx.name for idx in pc.list_indexes()]:
    st.warning(f"⚠️ Pinecone index '{index_name}' not found.")
else:
    index = pc.Index(index_name)
    st.success("✅ Pinecone connected successfully.")

# ---------- Helper Functions ----------
def embed_text(text: str):
    """Generate embedding using OpenAI v1 API"""
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-large"
    )
    return response.data[0].embedding


def ask_llm(prompt: str, system_prompt: str = "You are a helpful assistant."):
    """Generate LLM response using OpenAI GPT-4 model"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content


def query_confluence_rag(question, top_k=5):
    """Perform RAG query: retrieve from Pinecone + augment with LLM"""
    try:
        query_emb = embed_text(question)
        res = index.query(
            vector=query_emb,
            top_k=top_k,
            include_metadata=True
        )

        if not res.matches:
            return "No relevant information found.", []

        context_blocks = []
        for match in res.matches:
            meta = match.metadata
            title = meta.get("title", "Untitled Page")
            content = meta.get("text", "")
            url = meta.get("url", "#")
            context_blocks.append(f"### [{title}]({url})\n{content}\n")

        context_text = "\n\n".join(context_blocks)
        prompt = f"Use the following Confluence knowledge base articles to answer the question.\n\n{context_text}\n\nQuestion: {question}"

        answer = ask_llm(prompt)
        sources = [m.metadata.get("url", "#") for m in res.matches]
        return answer, sources

    except Exception as e:
        return f"Error during query: {e}", []


# ---------- Streamlit UI ----------
st.markdown("---")
st.subheader("🔍 Ask your Confluence questions")

question = st.text_input("Ask a question:")
if st.button("Search") and question:
    with st.spinner("Thinking..."):
        answer, sources = query_confluence_rag(question)
    st.subheader("🤖 Answer:")
    st.write(answer)

    if sources:
        st.markdown("##### 📚 Sources:")
        for s in sources:
            st.markdown(f"- [{s}]({s})")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit, Pinecone, and OpenAI.")
