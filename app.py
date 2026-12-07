import os
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from docx import Document as DocxDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_NAME = "AskMyDoc"
LLM_MODEL = "openai/gpt-oss-20b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NOT_FOUND = "I could not find the answer in the document."

st.set_page_config(page_title=APP_NAME, page_icon="📄", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap');

:root {
    --ink: #12302F;
    --deep: #0F3D3E;
    --paper: #F4F7F6;
    --card: #FFFFFF;
    --amber: #F2A93B;
    --line: #D7E0DE;
    --muted: #5B706E;
}

.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {
    font-family: 'Source Sans 3', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .stApp .hero-title, .stApp .title-bar {
    font-family: 'Bricolage Grotesque', sans-serif;
    letter-spacing: -0.01em;
}
/* keep Streamlit's own icon font so icons don't turn into text */
.stApp [data-testid="stIconMaterial"],
.stApp .material-symbols-rounded,
.stApp span[class*="material"] {
    font-family: 'Material Symbols Rounded' !important;
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

.stApp { background: var(--paper); color: var(--ink); }
.block-container { padding-top: 2rem; max-width: 900px; }

/* sidebar */
section[data-testid="stSidebar"] { background: var(--deep); overflow-x: hidden; }
section[data-testid="stSidebar"] * { color: #E8F1EF; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #FFFFFF; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.06);
    border: 1.5px dashed rgba(255,255,255,0.35);
    border-radius: 10px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: var(--amber); color: #2A1B00; border: none; font-weight: 600;
}
section[data-testid="stSidebar"] .stButton > button {
    background: var(--amber); color: #2A1B00; border: none; font-weight: 600;
    border-radius: 8px; width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover { filter: brightness(1.08); }
section[data-testid="stSidebar"] .stButton > button:focus-visible { outline: 3px solid #fff; outline-offset: 2px; }
section[data-testid="stSidebar"] .stButton > button:disabled { background: rgba(255,255,255,0.15); color: rgba(255,255,255,0.5); }

/* the one memorable thing: the document "sheet" empty state */
.sheet {
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 6px solid var(--amber);
    border-radius: 6px;
    padding: 2.2rem 2.4rem;
    margin-top: 1rem;
    box-shadow: 0 1px 0 var(--line);
}
.stApp .sheet .hero-title { font-size: 2.6rem; line-height: 1.1; color: var(--deep); margin: 0 0 .8rem 0; font-weight: 700; }
.stApp .sheet .hero-sub { font-size: 1.15rem; line-height: 1.5; color: var(--muted); max-width: 60ch; margin: 0; }
.stApp .sheet .formats { margin-top: 1.4rem; color: var(--muted); font-size: .95rem; }

.doc-pill {
    background: rgba(255,255,255,0.08);
    border-radius: 8px; padding: .45rem .7rem; margin-bottom: .4rem;
    font-size: .92rem; word-break: break-word;
}
.title-bar { color: var(--deep); font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.5rem; margin-bottom: .2rem; }
.subtle { color: var(--muted); font-size: .95rem; margin-bottom: 1rem; }

/* chat */
[data-testid="stChatMessage"] {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1rem;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: var(--ink); }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--paper) !important; }
[data-testid="stChatInput"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stChatInput"] textarea { color: var(--ink); background: transparent; }
.src-title { font-weight: 600; color: var(--deep); }
.src-text { color: var(--muted); font-size: .9rem; margin-bottom: .8rem; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- helpers
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant.\n\n"
            "Use ONLY the provided context to answer the question.\n\n"
            f'If the answer is not present in the context, say: "{NOT_FOUND}"',
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_llm():
    return ChatGroq(model=LLM_MODEL)


def load_file(path: str, name: str) -> list[Document]:
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        docs = PyPDFLoader(path).load()
    elif ext == ".docx":
        doc = DocxDocument(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        docs = [Document(page_content=text, metadata={})]
    elif ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            docs = [Document(page_content=f.read(), metadata={})]
    else:
        raise ValueError(f"{name}: unsupported file type")
    for d in docs:
        d.metadata["source"] = name
    return docs


def build_store(uploaded_files):
    all_docs: list[Document] = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in uploaded_files:
            path = os.path.join(tmp, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            all_docs.extend(load_file(path, f.name))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = [c for c in splitter.split_documents(all_docs) if c.page_content.strip()]
    if not chunks:
        raise ValueError(
            "No readable text found. If this is a scanned PDF (images only), it needs OCR first."
        )

    # In-memory Chroma: nothing is saved to disk, so no old data is left behind.
    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=f"session_{uuid.uuid4().hex}",
    )
    return store, len(chunks)


def reset_all():
    store = st.session_state.get("store")
    if store is not None:
        try:
            store.delete_collection()
        except Exception:
            pass
    st.session_state.store = None
    st.session_state.doc_names = []
    st.session_state.chunk_count = 0
    st.session_state.messages = []
    st.session_state.uploader_key += 1


# ---------------------------------------------------------------- state
st.session_state.setdefault("store", None)
st.session_state.setdefault("doc_names", [])
st.session_state.setdefault("chunk_count", 0)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"## {APP_NAME}")
    st.caption("Upload your own files, then ask questions about them.")

    if not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Groq API key", type="password", help="Get one free at console.groq.com")
        if key:
            os.environ["GROQ_API_KEY"] = key

    files = st.file_uploader(
        "Your documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.button("Process documents", disabled=not files):
        with st.spinner("Reading and indexing your documents..."):
            try:
                if st.session_state.store is not None:
                    try:
                        st.session_state.store.delete_collection()
                    except Exception:
                        pass
                store, n = build_store(files)
                st.session_state.store = store
                st.session_state.chunk_count = n
                st.session_state.doc_names = [f.name for f in files]
                st.session_state.messages = []
            except Exception as e:
                st.error(str(e))

    if st.session_state.store is not None:
        st.markdown("---")
        st.markdown("**Ready to answer from:**")
        for name in st.session_state.doc_names:
            st.markdown(f'<div class="doc-pill">{name}</div>', unsafe_allow_html=True)
        st.caption(f"{st.session_state.chunk_count} text chunks indexed")
        if st.button("Remove documents and start over"):
            reset_all()
            st.rerun()

# ---------------------------------------------------------------- main
if st.session_state.store is None:
    st.markdown(
        f"""
<div class="sheet">
  <div class="hero-title">Ask your document anything.</div>
  <div class="hero-sub">Upload a PDF, Word file, or text file in the sidebar. Answers come only from what is in your file, with the exact passages shown underneath.</div>
  <div class="formats">Supported: PDF, DOCX, TXT, MD. Your files are not saved after you close the app.</div>
</div>
""",
        unsafe_allow_html=True,
    )
else:
    st.markdown(f'<div class="title-bar">{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="subtle">Asking about: {", ".join(st.session_state.doc_names)}</div>',
        unsafe_allow_html=True,
    )

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Passages used"):
                    for s in m["sources"]:
                        st.markdown(f'<div class="src-title">{s["label"]}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="src-text">{s["text"]}</div>', unsafe_allow_html=True)

query = st.chat_input(
    "Ask a question about your document",
    disabled=st.session_state.store is None,
)

if query and st.session_state.store is not None:
    if not os.getenv("GROQ_API_KEY"):
        st.error("Add your Groq API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    retriever = st.session_state.store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )

    with st.chat_message("assistant"):
        try:
            docs = retriever.invoke(query)
            context = "\n\n".join(d.page_content for d in docs)
            final_prompt = PROMPT.invoke({"context": context, "question": query})

            def token_stream():
                for chunk in get_llm().stream(final_prompt):
                    if chunk.content:
                        yield chunk.content

            answer = st.write_stream(token_stream())

            sources = []
            for d in docs:
                label = d.metadata.get("source", "document")
                if "page" in d.metadata:
                    label += f", page {int(d.metadata['page']) + 1}"
                text = d.page_content.strip().replace("\n", " ")
                sources.append({"label": label, "text": text[:350] + ("..." if len(text) > 350 else "")})

            if answer.strip() != NOT_FOUND:
                with st.expander("Passages used"):
                    for s in sources:
                        st.markdown(f'<div class="src-title">{s["label"]}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="src-text">{s["text"]}</div>', unsafe_allow_html=True)
            else:
                sources = []

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")