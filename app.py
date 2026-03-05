"""
Document Question Answering System using RAG
============================================
Architecture: PDF Upload → Text Splitting → HuggingFace Embeddings
             → FAISS Vector Store → RetrievalQA Chain → Streamlit UI

BONUS FEATURES IMPLEMENTED:
  ✅ Multi-document upload (upload multiple PDFs at once)
  ✅ Chunk similarity scores displayed
  ✅ Conversation memory (remembers previous Q&A in session)
  ✅ Query rewriting (auto-rewrites vague questions before retrieval)

Author: AI Engineer
Model: all-MiniLM-L6-v2 (HuggingFace Embeddings) + GPT-2 (LLM) — No API key required
"""

import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — Dark premium theme
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:    #0a0a0f;
    --bg-secondary:  #111118;
    --bg-card:       #16161f;
    --bg-hover:      #1e1e2a;
    --accent:        #7c6aff;
    --accent-soft:   #a594ff;
    --accent-glow:   rgba(124, 106, 255, 0.15);
    --gold:          #f0c060;
    --green:         #4ade80;
    --red:           #f87171;
    --text-primary:  #f0eeff;
    --text-secondary:#9990bb;
    --text-muted:    #5a5470;
    --border:        rgba(124, 106, 255, 0.18);
    --border-soft:   rgba(255,255,255,0.06);
    --radius:        14px;
    --radius-sm:     8px;
}

/* ── Global reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-primary) !important;
    font-family: 'DM Sans', sans-serif;
    color: var(--text-primary);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 50% at 10% 0%, rgba(124,106,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(90,60,200,0.05) 0%, transparent 60%),
        var(--bg-primary) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-soft) !important;
}
[data-testid="stSidebar"] > div { padding-top: 2rem; }

/* ── Main content padding ── */
.block-container {
    padding: 2.5rem 3rem 3rem 3rem !important;
    max-width: 1100px !important;
}

/* ── Typography ── */
h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text-primary) !important;
}

/* ── Streamlit text inputs ── */
[data-testid="stTextInput"] input {
    background: var(--bg-card) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
    outline: none !important;
}
[data-testid="stTextInput"] label {
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

/* ── Text areas ── */
[data-testid="stTextArea"] textarea {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
    line-height: 1.6 !important;
}

/* ── Buttons ── */
[data-testid="stButton"] button {
    background: linear-gradient(135deg, var(--accent) 0%, #5a48d0 100%) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    color: #fff !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.6rem 1.6rem !important;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 20px rgba(124,106,255,0.3) !important;
}
[data-testid="stButton"] button:hover {
    opacity: 0.92 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px rgba(124,106,255,0.45) !important;
}
[data-testid="stButton"] button:disabled {
    background: var(--bg-hover) !important;
    box-shadow: none !important;
    opacity: 0.5 !important;
    transform: none !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1.5rem !important;
    transition: border-color 0.2s, background 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-soft) !important;
    background: var(--bg-hover) !important;
}
[data-testid="stFileUploader"] label {
    color: var(--text-secondary) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stMetric"] label {
    color: var(--text-muted) !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
[data-testid="stMetricValue"] {
    color: var(--accent-soft) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 1.1rem !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius) !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stExpander"] summary {
    color: var(--text-secondary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
}

/* ── Checkbox ── */
[data-testid="stCheckbox"] label {
    color: var(--text-secondary) !important;
    font-size: 0.88rem !important;
}

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border-soft) !important;
    margin: 1.5rem 0 !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent) !important; }

/* ── Custom component classes ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1.1;
    background: linear-gradient(135deg, #f0eeff 0%, var(--accent-soft) 60%, var(--gold) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}

.hero-sub {
    color: var(--text-secondary);
    font-size: 1rem;
    font-weight: 300;
    letter-spacing: 0.02em;
    margin-bottom: 2rem;
}

.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.4rem;
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 1rem;
}

.answer-box {
    background: linear-gradient(135deg, var(--bg-card) 0%, rgba(124,106,255,0.06) 100%);
    border: 1.5px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem 1.75rem;
    margin: 1rem 0 1.5rem 0;
    position: relative;
    overflow: hidden;
}

.answer-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--gold));
}

.answer-box p {
    font-size: 1.05rem;
    line-height: 1.75;
    color: var(--text-primary);
    margin: 0;
    font-weight: 400;
}

.answer-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-soft);
    margin-bottom: 0.6rem;
}

.chunk-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
    overflow: hidden;
}

.chunk-card:hover {
    border-color: var(--border);
    background: var(--bg-hover);
}

.chunk-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: linear-gradient(180deg, var(--accent), transparent);
    border-radius: 3px 0 0 3px;
}

.chunk-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.75rem;
}

.chunk-rank {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    color: var(--accent);
    background: var(--accent-glow);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.2rem 0.5rem;
    letter-spacing: 0.08em;
}

.chunk-meta {
    font-size: 0.78rem;
    color: var(--text-muted);
    font-family: 'DM Mono', monospace;
}

.score-pill {
    margin-left: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.2rem 0.65rem;
    border-radius: 20px;
    border: 1px solid;
}

.score-high   { color: var(--green); border-color: rgba(74,222,128,0.3); background: rgba(74,222,128,0.07); }
.score-medium { color: var(--gold);  border-color: rgba(240,192,96,0.3);  background: rgba(240,192,96,0.07); }
.score-low    { color: var(--text-muted); border-color: var(--border-soft); background: transparent; }

.chunk-text {
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.65;
    color: var(--text-secondary);
    white-space: pre-wrap;
    word-break: break-word;
}

.stat-row {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 1.25rem;
    flex-wrap: wrap;
}

.stat-pill {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-secondary);
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 20px;
    padding: 0.3rem 0.85rem;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}

.stat-pill span { color: var(--accent-soft); font-weight: 500; }

.doc-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.8rem;
    color: var(--text-secondary);
    background: var(--bg-secondary);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-sm);
    padding: 0.35rem 0.75rem;
    margin: 0.2rem;
}

.rewrite-box {
    background: rgba(124,106,255,0.06);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.65rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    color: var(--text-secondary);
}

.rewrite-box strong { color: var(--accent-soft); }

.history-item {
    background: var(--bg-secondary);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1rem;
    margin-bottom: 0.5rem;
    border-left: 2px solid var(--accent);
}

.history-q { font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.3rem; }
.history-a { font-size: 0.88rem; color: var(--text-primary); }

.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent-soft), var(--gold));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}

.sidebar-tagline {
    font-size: 0.72rem;
    color: var(--text-muted);
    letter-spacing: 0.06em;
    margin-bottom: 1.5rem;
}

.config-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0;
    border-bottom: 1px solid var(--border-soft);
    font-size: 0.8rem;
}

.config-key   { color: var(--text-muted); }
.config-value {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: var(--accent-soft);
    background: var(--accent-glow);
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
}

.bonus-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.75rem;
    color: var(--green);
    background: rgba(74,222,128,0.07);
    border: 1px solid rgba(74,222,128,0.2);
    border-radius: 20px;
    padding: 0.25rem 0.65rem;
    margin: 0.2rem 0;
}

.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: var(--text-muted);
}

.empty-icon  { font-size: 3.5rem; margin-bottom: 1rem; opacity: 0.6; }
.empty-title { font-family: 'Syne', sans-serif; font-size: 1.1rem; color: var(--text-secondary); margin-bottom: 0.5rem; }
.empty-desc  { font-size: 0.85rem; line-height: 1.6; }

/* ── Streamlit success/info/warning override ── */
[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--border-soft) !important;
    background: var(--bg-card) !important;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME       = "gpt2"
CHUNK_SIZE           = 500
CHUNK_OVERLAP        = 100
TOP_K_CHUNKS         = 3


# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ──────────────────────────────────────────────────────────────────────────────
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0


# ──────────────────────────────────────────────────────────────────────────────
# BACKEND HELPERS (unchanged logic)
# ──────────────────────────────────────────────────────────────────────────────
def load_and_split_pdf(file_bytes: bytes, filename: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    loader = PyPDFLoader(tmp_path)
    pages  = loader.load()
    for page in pages:
        page.metadata["source_file"] = filename
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    os.unlink(tmp_path)
    return chunks


@st.cache_resource(show_spinner=False)
def get_embeddings_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_or_update_vector_store(new_chunks, existing_store=None):
    embeddings = get_embeddings_model()
    if existing_store is None:
        return FAISS.from_documents(new_chunks, embeddings)
    new_store = FAISS.from_documents(new_chunks, embeddings)
    existing_store.merge_from(new_store)
    return existing_store


@st.cache_resource(show_spinner=False)
def build_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME, torch_dtype=torch.float32)
    pipe  = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=100, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return HuggingFacePipeline(pipeline=pipe)


def ensure_llm_loaded():
    if st.session_state.llm is None:
        with st.spinner("⏳ Loading GPT-2 language model…"):
            st.session_state.llm = build_llm()


def extract_answer(full_output: str, prompt: str) -> str:
    if full_output.startswith(prompt):
        answer = full_output[len(prompt):].strip()
    else:
        marker = "Answer:"
        idx    = full_output.rfind(marker)
        answer = full_output[idx + len(marker):].strip() if idx != -1 else full_output.strip()
    for sep in ["\n", ". "]:
        if sep in answer:
            answer = answer.split(sep)[0].strip()
            break
    return answer if answer else "I don't know based on the provided context."


def rewrite_query(llm, original_query: str) -> str:
    prompt    = f"Rewrite this question to be more specific for document search.\nQuestion: {original_query}\nRewritten:"
    output    = llm.invoke(prompt)
    rewritten = extract_answer(output, prompt).split("\n")[0].strip()
    return rewritten if len(rewritten) > 5 else original_query


def build_prompt_with_memory(query: str, context: str, history: list) -> str:
    memory_text = ""
    if history:
        memory_text = "Previous Q&A:\n"
        for q, a in history[-2:]:
            memory_text += f"Q: {q}\nA: {a}\n"
        memory_text += "\n"
    return (
        f"{memory_text}Context: {context[:800]}\n\n"
        f"Question: {query}\nAnswer:"
    )


def run_qa(vector_store, llm, query: str, history: list, rewrite: bool = True):
    retriever       = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K_CHUNKS})
    rewritten_query = rewrite_query(llm, query) if rewrite else query
    docs            = retriever.invoke(rewritten_query)
    context         = "\n\n".join(doc.page_content for doc in docs)
    prompt          = build_prompt_with_memory(query, context, history)
    raw_output      = llm.invoke(prompt)
    answer          = extract_answer(raw_output, prompt)
    return {"result": answer, "source_documents": docs, "rewritten_query": rewritten_query}


def similarity_search_with_scores(vector_store, query: str):
    return vector_store.similarity_search_with_score(query, k=TOP_K_CHUNKS)


def score_class(pct: float) -> str:
    if pct >= 0.65: return "score-high"
    if pct >= 0.40: return "score-medium"
    return "score-low"


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🧠 DocMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">RAG · LOCAL · NO API KEY</div>', unsafe_allow_html=True)

    st.markdown("**Configuration**")
    configs = [
        ("Embeddings",  "all-MiniLM-L6-v2"),
        ("LLM",         "GPT-2"),
        ("Chunk size",  str(CHUNK_SIZE)),
        ("Overlap",     str(CHUNK_OVERLAP)),
        ("Top-K",       str(TOP_K_CHUNKS)),
        ("Vector DB",   "FAISS"),
    ]
    for key, val in configs:
        st.markdown(
            f'<div class="config-row"><span class="config-key">{key}</span>'
            f'<span class="config-value">{val}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>**Bonus Features**", unsafe_allow_html=True)
    for feat in ["Multi-document upload", "Similarity scores", "Conversation memory", "Query rewriting"]:
        st.markdown(f'<div class="bonus-chip">✦ {feat}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    rewrite_toggle = st.checkbox("🔄 Enable query rewriting", value=True)

    if st.button("Clear History"):
        st.session_state.conversation_history = []
        st.success("Conversation cleared.")

    if st.session_state.processed_files:
        st.markdown("<br>**Indexed Documents**", unsafe_allow_html=True)
        for name in st.session_state.processed_files:
            short = name[:22] + "…" if len(name) > 25 else name
            st.markdown(f'<div class="doc-tag">📄 {short}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="stat-pill" style="margin-top:0.5rem">Chunks indexed: '
            f'<span>{st.session_state.total_chunks}</span></div>',
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Document Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload PDFs · Ask questions · Get grounded answers powered by local RAG</div>',
    unsafe_allow_html=True,
)

# Stats row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Documents", len(st.session_state.processed_files))
with col2:
    st.metric("Chunks", st.session_state.total_chunks)
with col3:
    st.metric("Questions asked", len(st.session_state.conversation_history))
with col4:
    st.metric("Top-K Retrieval", TOP_K_CHUNKS)

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — UPLOAD
# ──────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Step 01</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Upload Documents</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Drop one or more PDF files here",
    type=["pdf"],
    accept_multiple_files=True,
    help="Multiple PDFs are merged into a single index.",
    label_visibility="collapsed",
)

if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]

    if new_files:
        all_new_chunks = []
        progress = st.progress(0, text="Processing documents…")

        for i, uploaded_file in enumerate(new_files):
            file_bytes = uploaded_file.read()
            progress.progress((i) / len(new_files), text=f"Splitting {uploaded_file.name}…")
            chunks = load_and_split_pdf(file_bytes, uploaded_file.name)
            all_new_chunks.extend(chunks)
            st.session_state.processed_files.append(uploaded_file.name)
            st.session_state.total_chunks += len(chunks)

        progress.progress(0.8, text="Building FAISS index…")
        st.session_state.vector_store = build_or_update_vector_store(
            all_new_chunks, st.session_state.vector_store
        )
        progress.progress(0.95, text="Loading language model…")
        ensure_llm_loaded()
        progress.progress(1.0, text="Ready!")
        progress.empty()

        # Show indexed file tags
        tags_html = "".join(
            f'<div class="doc-tag">📄 {f.name} &nbsp;<span style="color:var(--green)">+{len(load_and_split_pdf(f.read(), f.name)) if False else ""}</span></div>'
            for f in new_files
        )
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin:0.75rem 0">'
            + "".join(f'<div class="doc-tag">📄 {f.name}</div>' for f in new_files)
            + '</div>',
            unsafe_allow_html=True,
        )
        st.success(f"✅ {len(new_files)} document(s) indexed — {st.session_state.total_chunks} total chunks in FAISS.")

    else:
        docs_html = "".join(f'<div class="doc-tag">📄 {n}</div>' for n in st.session_state.processed_files)
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin:0.5rem 0">{docs_html}</div>',
            unsafe_allow_html=True,
        )
        st.info(f"All {len(st.session_state.processed_files)} document(s) already indexed.")

    # Chunk preview expander
    with st.expander("🔍 Preview indexed chunks"):
        preview_chunks_raw = []
        for f in uploaded_files[:1]:
            raw = f.read()
            if raw:
                preview_chunks_raw = load_and_split_pdf(raw, f.name)
                break
        if preview_chunks_raw:
            for i, chunk in enumerate(preview_chunks_raw[:4]):
                pg = chunk.metadata.get("page", "?")
                txt = chunk.page_content[:280] + ("…" if len(chunk.page_content) > 280 else "")
                st.markdown(
                    f'<div class="chunk-card">'
                    f'<div class="chunk-header">'
                    f'<span class="chunk-rank">CHUNK {i+1}</span>'
                    f'<span class="chunk-meta">Page {pg}</span>'
                    f'</div>'
                    f'<div class="chunk-text">{txt}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2 — ASK
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Step 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Ask a Question</div>', unsafe_allow_html=True)

    # Conversation history
    if st.session_state.conversation_history:
        with st.expander(f"💬 Conversation history — {len(st.session_state.conversation_history)} turn(s)"):
            for i, (q, a) in enumerate(st.session_state.conversation_history, 1):
                st.markdown(
                    f'<div class="history-item">'
                    f'<div class="history-q">Q{i} &nbsp;·&nbsp; {q}</div>'
                    f'<div class="history-a">{a}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    question = st.text_input(
        "YOUR QUESTION",
        placeholder="e.g. What is the recommended dosage of Paracetamol?",
    )

    ask_col, _ = st.columns([1, 3])
    with ask_col:
        ask_btn = st.button("🔎  Get Answer", disabled=not question.strip(), use_container_width=True)

    if ask_btn and question.strip():
        ensure_llm_loaded()

        # Query rewriting
        rewritten_preview = question
        if rewrite_toggle:
            with st.spinner("✏️ Rewriting query…"):
                rewritten_preview = rewrite_query(st.session_state.llm, question)
            if rewritten_preview.lower().strip() != question.lower().strip():
                st.markdown(
                    f'<div class="rewrite-box">✏️ <strong>Rewritten query:</strong> {rewritten_preview}</div>',
                    unsafe_allow_html=True,
                )

        # Retrieval
        with st.spinner("🔍 Retrieving relevant chunks…"):
            scored_chunks = similarity_search_with_scores(st.session_state.vector_store, question)

        # Generation
        with st.spinner("🤔 Generating answer…"):
            result = run_qa(
                st.session_state.vector_store,
                st.session_state.llm,
                question,
                st.session_state.conversation_history,
                rewrite=rewrite_toggle,
            )

        answer = result.get("result", "No answer found.")
        st.session_state.conversation_history.append((question, answer))

        # ── Answer display ──
        st.markdown("---")
        st.markdown('<div class="section-label">Answer</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="answer-box">'
            f'<div class="answer-label">Generated response</div>'
            f'<p>{answer}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Retrieved chunks ──
        st.markdown('<div class="section-label">Retrieved Evidence</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-title">Top {TOP_K_CHUNKS} Matching Chunks</div>',
            unsafe_allow_html=True,
        )

        for rank, (doc, score) in enumerate(scored_chunks, start=1):
            sim      = max(0.0, 1.0 - float(score))
            src      = doc.metadata.get("source_file", "unknown")
            pg       = doc.metadata.get("page", "?")
            sclass   = score_class(sim)
            txt      = doc.page_content

            st.markdown(
                f'<div class="chunk-card">'
                f'<div class="chunk-header">'
                f'<span class="chunk-rank">#{rank}</span>'
                f'<span class="chunk-meta">📄 {src} &nbsp;·&nbsp; Page {pg}</span>'
                f'<span class="score-pill {sclass}">{sim:.1%} match</span>'
                f'</div>'
                f'<div class="chunk-text">{txt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

else:
    # Empty state
    st.markdown(
        '<div class="empty-state">'
        '<div class="empty-icon">📂</div>'
        '<div class="empty-title">No documents uploaded yet</div>'
        '<div class="empty-desc">Upload one or more PDF files above to begin.<br>'
        'Your documents will be chunked, embedded, and indexed automatically.</div>'
        '</div>',
        unsafe_allow_html=True,
    )