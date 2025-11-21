import os
import streamlit as st
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter  # updated import
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document  # unified import for modular 0.1.17 stack
from chromadb.config import Settings
import datetime
import json
import httpx  # added for Gen AI Lab client
import requests  # added
import tiktoken  # added

# Monkey-patch tiktoken so it always reads the local encoding file instead of calling requests.get
try:
    import tiktoken.load as _tk_load

    LOCAL_TK_FILE = os.path.join("token", "cl100k_base.tiktoken")

    def _read_file_local(blobpath: str) -> bytes:  # type: ignore[override]
        if os.path.exists(LOCAL_TK_FILE):
            with open(LOCAL_TK_FILE, "rb") as f:
                return f.read()
        # Fallback to original behavior only if local file is missing
        return _tk_load._read_file_orig(blobpath)  # type: ignore[attr-defined]

    if not hasattr(_tk_load, "_read_file_orig"):
        _tk_load._read_file_orig = _tk_load.read_file  # type: ignore[attr-defined]
        _tk_load.read_file = _read_file_local  # type: ignore[assignment]
except Exception:
    # If anything goes wrong, let tiktoken behave as normal
    pass

# NOTE: App built against pinned versions: langchain==0.1.17 and related split packages.
# Avoid using newer callback or Runnable features not present in this version.
# Ensure fpdf is installed for export (listed in requirements). If missing, install: pip install fpdf

# --- Config ---
DATA_DIR = "data"
VECTOR_DIR = "vectorstore"
EXPORT_DIR = "exports"
TOKEN_FILE = os.path.join("token", os.listdir("token")[0]) if os.path.isdir("token") and os.listdir("token") else None
API_KEY_FILE = "api_key.txt"

os.makedirs(EXPORT_DIR, exist_ok=True)

BASE_URL = "https://genailab.tcs.in"  # Handbook-approved endpoint
ALLOWED_CHAT_MODELS = [
    "azure/genailab-maas-gpt-4o-mini",
    "azure/genailab-maas-gpt-4o",
    "azure_ai/genailab-maas-DeepSeek-V3-0324",
    "azure_ai/genailab-maas-DeepSeek-R1",
    "azure_ai/genailab-maas-Llama-3.3-70B-Instruct",
]
EMBEDDING_MODEL = "azure/genailab-maas-text-embedding-3-large"
TIKTOKEN_CACHE_DIR = os.path.join("token")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", TIKTOKEN_CACHE_DIR)

def ensure_tiktoken_local():
    """Ensure tiktoken uses a local cl100k_base.tiktoken and never calls HTTPS.

    We rely on the file already being present in the ./token folder.
    If it's missing, we show an error instead of trying to download it.
    """
    os.makedirs(TIKTOKEN_CACHE_DIR, exist_ok=True)
    enc_file = os.path.join(TIKTOKEN_CACHE_DIR, "cl100k_base.tiktoken")

    # If the encoding file exists locally, tiktoken will load it from the cache dir.
    if os.path.exists(enc_file):
        return

    # No network calls here: just instruct the user to provide the file.
    st.error(
        "Local tiktoken encoding file 'cl100k_base.tiktoken' is missing in the 'token' folder. "
        "Please copy it there and restart the app."
    )

ensure_tiktoken_local()

# --- Utils ---
def read_api_key() -> str:
    # expects line like: API-key = "sk-..."
    if not os.path.exists(API_KEY_FILE):
        return os.getenv("OPENAI_API_KEY", "")
    with open(API_KEY_FILE, "r", encoding="utf-8") as f:
        content = f.read().strip()
    if "=" in content:
        return content.split("=")[-1].strip().strip('"')
    return content

API_KEY = read_api_key()
os.environ["OPENAI_API_KEY"] = API_KEY

def get_http_client():
    return httpx.Client(verify=False)

# Auto-load token (no user prompt)
APP_TOKEN = None
if TOKEN_FILE and os.path.exists(TOKEN_FILE):
    with open(TOKEN_FILE, "r", encoding="utf-8") as f:
        APP_TOKEN = f.read().strip()

# --- Ingestion helper (quick) ---
def load_documents() -> List[Document]:
    docs: List[Document] = []
    if not os.path.isdir(DATA_DIR):
        return docs
    for root, _, files in os.walk(DATA_DIR):
        for name in files:
            path = os.path.join(root, name)
            if name.lower().endswith(".pdf"):
                try:
                    loader = PyPDFLoader(path)
                    docs.extend(loader.load())
                except Exception as e:
                    st.warning(f"Failed PDF {name}: {e}")
            elif name.lower().endswith(('.txt', '.md')):
                try:
                    loader = TextLoader(path, encoding='utf-8')
                    docs.extend(loader.load())
                except Exception as e:
                    st.warning(f"Failed text {name}: {e}")
    return docs

@st.cache_resource(show_spinner=False)
def build_vectorstore() -> Chroma:
    if not os.path.isdir(DATA_DIR):
        return None
    docs = load_documents()
    if not docs:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings()  # updated
    vectorstore = Chroma(collection_name="reg_docs", persist_directory=VECTOR_DIR, embedding_function=embeddings,
                         client_settings=Settings(anonymized_telemetry=False))
    # Add only if empty (internal _collection usage stable in pinned version)
    try:
        if vectorstore._collection.count() == 0:
            vectorstore.add_documents(chunks)
    except Exception:
        vectorstore.add_documents(chunks)
    return vectorstore

@st.cache_resource(show_spinner=False)
def get_llm(selected_model: str):
    return ChatOpenAI(
        base_url=BASE_URL,
        model=selected_model,
        api_key=os.getenv("OPENAI_API_KEY", ""),
        http_client=get_http_client(),
        temperature=0.1,
    )

def get_embeddings():
    return OpenAIEmbeddings(
        base_url=BASE_URL,
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENAI_API_KEY", ""),
        http_client=get_http_client(),
    )

# --- Retrieval + Answer ---

def answer_query(query: str, vectorstore: Chroma, selected_model: str) -> Dict:
    # Use direct similarity_search for compatibility with pinned versions
    docs = vectorstore.similarity_search(query, k=5) if vectorstore else []
    context = "\n\n".join([f"Source {i+1} ({d.metadata.get('source','unknown')}):\n{d.page_content}" for i, d in enumerate(docs)])
    system_prompt = (
        "You are a compliance assistant for capital markets. Answer the user question using ONLY the provided regulatory context. "
        "Cite sources by filename. If unsure, state uncertainty and suggest needed documents."
    )
    llm = get_llm(selected_model)
    messages = [
        ("system", system_prompt),
        ("user", f"Context:\n{context}\n\nQuestion: {query}\nProvide: concise answer + obligations summary + cited excerpts.")
    ]
    response = llm.invoke(messages)
    return {"answer": response.content, "sources": [d.metadata.get("source", "") for d in docs], "raw_docs": docs}

# --- UI ---
st.set_page_config(page_title="Regulatory Compliance Query Agent", layout="wide")

st.title("Capital Markets Regulatory Compliance Query Agent")
st.caption("Ask questions against the ingested regulatory corpus. Hackathon prototype – not legal advice.")

if not API_KEY:
    st.error("Missing OpenAI API key. Add to api_key.txt or set OPENAI_API_KEY.")
    st.stop()

# Token status display only (no input required)
if APP_TOKEN:
    st.caption("Access token loaded from file.")
else:
    st.warning("Token file missing; proceeding without additional access gate.")

# Sidebar for model selection, upload, and context
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    selected_model = st.selectbox(
        "Model",
        ALLOWED_CHAT_MODELS,
        index=0,
        help="Models allowed per handbook",
    )

    st.markdown("---")
    st.markdown("### 📄 Upload documents")
    uploaded_files = st.file_uploader(
        "Add PDFs or text files to the knowledge base",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        os.makedirs(DATA_DIR, exist_ok=True)
        for f in uploaded_files:
            save_path = os.path.join(DATA_DIR, f.name)
            with open(save_path, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to '{DATA_DIR}'")

        # Invalidate cached vectorstore so the next build_vectorstore() call rebuilds
        try:
            build_vectorstore.clear()  # type: ignore[attr-defined]
        except Exception:
            st.info("Please manually reload the app to refresh the vector store.")

    st.markdown("---")
    if "messages" in st.session_state:
        st.markdown("**Session**")
        st.write(f"Messages: {len(st.session_state.messages)}")

# Build / load vectorstore after potential uploads
vectorstore = build_vectorstore()
if vectorstore is None:
    st.warning("No documents ingested yet. Add PDFs/TXT under data/ or via the uploader and reload.")
else:
    st.success("Vector store ready.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts with role/content/meta

# Layout: chat history + input (ChatGPT-like)
chat_container = st.container()

with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['content']}")
        else:
            st.markdown(f"**Assistant:** {msg['content']}")
        st.markdown("---")

user_input = st.chat_input("Ask a compliance question, e.g. Basel III LCR obligations")

if user_input and vectorstore:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.spinner("Retrieving & generating answer..."):
        result = answer_query(user_input, vectorstore, selected_model)
    answer_text = result["answer"]
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "meta": {"sources": result["sources"], "model": selected_model},
        }
    )
    with chat_container:
        st.markdown(f"**You:** {user_input}")
        st.markdown(f"**Assistant:** {answer_text}")
        st.markdown("---")

# Export chat history
if st.session_state.messages:
    if st.button("Export Chat History"):
        from fpdf import FPDF
        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.cell(0, 10, "Regulatory Compliance Chat History", ln=1)
            pdf.cell(0, 10, f"Generated: {datetime.datetime.utcnow().isoformat()} UTC", ln=1)
            pdf.ln(5)
            for i, msg in enumerate(st.session_state.messages, start=1):
                who = "User" if msg["role"] == "user" else "Assistant"
                pdf.multi_cell(0, 8, f"{who} {i}: {msg['content']}")
                pdf.ln(2)
            out_path = os.path.join(EXPORT_DIR, f"chat_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf")
            pdf.output(out_path)
            st.success(f"Exported to {out_path}")
        except Exception as e:
            st.error(f"PDF export failed: {e}. Install fpdf with 'pip install fpdf'.")
