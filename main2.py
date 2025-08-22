import streamlit as st
import os
import time
import importlib
from pathlib import Path
import pandas as pd

from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema import Document
import pdfplumber

# -------------------
# CONFIG
# -------------------
st.set_page_config(page_title="📑 DRHP Compliance Checker", layout="wide")

col1, col2 = st.columns([1, 5])  # Logo + Title
with col1:
    st.image("nse.jpeg", width=80)
with col2:
    st.markdown("<h1 style='margin-top: 15px;'>DRHP Compliance Checker</h1>", unsafe_allow_html=True)

# -------------------
# Custom Styling
# -------------------
st.markdown("""
<style>
.stApp { background-color: #FFFFFF; color: #333333; font-family: "Segoe UI", Arial, sans-serif; }
h1, h2, h3, h4, h5, h6 { color: #003366; }
a { color: #003366; text-decoration: none; }
a:hover { color: #FF9933; }
.stButton > button {
    background-color: #003366; color: white; font-weight: bold; border-radius: 6px; border: none;
    padding: 0.6em 1.2em; font-size: 16px; box-shadow: 0 4px 6px rgba(0,0,0,0.2); transition: all 0.2s ease-in-out;
}
.stButton > button:hover { background-color: #FF9933; color: white; transform: translateY(-2px);
    box-shadow: 0 6px 8px rgba(0,0,0,0.25); }
div.stAlert[data-baseweb="alert"] {
    background-color: #FF9933 !important; color: white !important; border-radius: 6px; padding: 12px; font-weight: bold;
}
div.stAlert[data-baseweb="alert"] p { color: white !important; }
.dataframe { font-size: 14px; color: #333333; }
</style>
""", unsafe_allow_html=True)

# -------------------
# LLM + Embeddings
# -------------------
llm = OllamaLLM(model="phi4:latest")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# -------------------
# PDF Loader
# -------------------
def load_pdf_docs(pdf_path):
    docs = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            tables = page.extract_tables()
            for table in tables:
                if table:
                    header = "| " + " | ".join(cell or "" for cell in table[0]) + " |"
                    separator = "| " + " | ".join("---" for _ in table[0]) + " |"
                    rows = ["| " + " | ".join(cell or "" for cell in row) + " |" for row in table[1:]]
                    table_text = "\n".join([header, separator] + rows)
                    text += "\n\n" + table_text
            docs.append(Document(page_content=text.strip(), metadata={"page": page_num}))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    return splitter.split_documents(docs)

# -------------------
# FAISS Store
# -------------------
def embed_pdf(pdf_path, index_dir):
    docs = load_pdf_docs(pdf_path)
    vectorstore = FAISS.from_documents(docs, embeddings)
    os.makedirs(os.path.dirname(index_dir), exist_ok=True)
    vectorstore.save_local(index_dir)
    return vectorstore

def load_existing_indexes():
    base_dir = Path("faiss_store")
    if not base_dir.exists():
        return []
    return [f.name for f in base_dir.iterdir() if f.is_dir()]

def load_vectorstore(pdf_name):
    index_dir = f"faiss_store/{pdf_name}"
    return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)

# -------------------
# Prompt Template
# -------------------
check_prompt = ChatPromptTemplate.from_template("""
You are an experienced exchange compliance expert reviewing a company's DRHP.

Instructions:
- Use ONLY the provided context.
- If relevant info is in a table, extract directly without paraphrasing.
- Include page numbers in parentheses.
- If not found, return exactly: "Not found in provided context."

<context>
{context}
</context>

Check: {check}
""")

def run_checks(vectorstore, checks):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    results = []
    for check in checks:
        docs = retriever.get_relevant_documents(check["query"])
        context = "\n\n".join(
            [f"(Page {doc.metadata.get('page', 'Unknown')+1}) {doc.page_content}" for doc in docs]
        )
        answer = llm.invoke(check_prompt.format(context=context, check=check["prompt"]))
        results.append({"Check": check["query"], "Answer": answer})
    return pd.DataFrame(results)

# -------------------
# Upload or Load PDF
# -------------------
with st.sidebar.expander("📥 Upload / Select DRHP PDF", expanded=True):
    uploaded_pdf = st.file_uploader("Upload DRHP PDF", type=["pdf"])
    existing_indexes = load_existing_indexes()

    if uploaded_pdf:
        pdf_name = Path(uploaded_pdf.name).stem
        pdf_path = Path(uploaded_pdf.name)
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
        st.session_state.pdf_path = str(pdf_path)   # keep path for finance
        vectorstore = embed_pdf(pdf_path, f"faiss_store/{pdf_name}")
        st.session_state.vectors = vectorstore
        st.session_state.pdf_name = pdf_name
        st.success(f"✅ Embedded {pdf_name} into FAISS store")

    elif existing_indexes:
        selected_pdf = st.selectbox("Select an existing PDF index", existing_indexes)
        if st.button("📄 Load Selected Index"):
            vectorstore = load_vectorstore(selected_pdf)
            st.session_state.vectors = vectorstore
            st.session_state.pdf_name = selected_pdf
            st.success(f"✅ Loaded index for {selected_pdf}")

# -------------------
# Sidebar Navigation
# -------------------
category_files = [f.stem for f in Path(".").glob("*.py") if f.stem not in ["main", "main2",]]

if "vectors" in st.session_state and category_files:
    selected_tab = st.sidebar.radio("📂 Navigation", [cat.capitalize() for cat in category_files])

    for cat in category_files:
        if selected_tab == cat.capitalize():
            module = importlib.import_module(cat)

            if cat.lower() == "qna":
                module.qna_tab(st.session_state.vectors, llm)
                break

            if cat.lower() == "finance":
                module.finance_tab(st.session_state.vectors, llm)
                break

            # Normal compliance check tabs
            st.header(f"{cat.capitalize()} Checks")
            if f"results_{cat}" not in st.session_state:
                st.session_state[f"results_{cat}"] = None

            if st.button(f"Run {cat.capitalize()} Checks", key=f"run_{cat}"):
                start = time.time()
                df_results = run_checks(st.session_state.vectors, module.checks)
                st.session_state[f"results_{cat}"] = df_results
                st.success(f"Completed in {round(time.time() - start, 2)} sec")

            if st.session_state[f"results_{cat}"] is not None:
                st.dataframe(st.session_state[f"results_{cat}"], use_container_width=True)
            break
else:
    st.info("📌 Upload a PDF to see category tabs.")
