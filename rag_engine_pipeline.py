# =============================================================================
# RAG ENGINE PIPELINE
# Retrieval Augmented Generation based Question Answering System
# ML4E Club - NIT Rourkela Induction Task
# =============================================================================


# =============================================================================
# SECTION 1 — IMPORTS & ENVIRONMENT SETUP
# =============================================================================

import os
from dotenv import load_dotenv
load_dotenv()
os.environ["USER_AGENT"] = "rag-engine-pipeline/1.0"

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, DirectoryLoader, WebBaseLoader
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_experimental.text_splitter import SemanticChunker

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

print("All imports loaded successfully.")
print(f"Groq API Key loaded: {'Yes' if GROQ_API_KEY else 'No - check .env file'}")


# =============================================================================
# SECTION 2 — DOCUMENT LOADERS
# Individual loader functions for each source type
# =============================================================================

def load_pdf(path: str):
    """Load a single PDF file using PyMuPDFLoader"""
    print(f"Loading PDF: {path}")
    docs = PyMuPDFLoader(path).load()
    print(f"Loaded {len(docs)} page(s)")
    return docs

def load_txt(path: str):
    """Load a single .txt file using TextLoader"""
    print(f"Loading TXT: {path}")
    docs = TextLoader(path, encoding="utf-8").load()
    print(f"Loaded {len(docs)} document(s)")
    return docs

def load_directory(path: str):
    """Load all PDFs and TXTs from a folder"""
    print(f"Loading Directory: {path}")
    pdf_docs = DirectoryLoader(path, glob="**/*.pdf", loader_cls=PyMuPDFLoader).load()
    txt_docs = DirectoryLoader(path, glob="**/*.txt", loader_cls=TextLoader).load()
    docs = pdf_docs + txt_docs
    print(f"Loaded {len(docs)} total document(s)")
    return docs

def load_web_url(url: str):
    """Load and parse a webpage using WebBaseLoader"""
    print(f"Loading URL: {url}")
    docs = WebBaseLoader(url).load()
    print(f"Loaded {len(docs)} document(s)")
    return docs

def load_youtube(url: str):
    """Load transcript from a YouTube video"""
    print(f"Loading YouTube: {url}")
    docs = YoutubeLoader.from_youtube_url(url).load()
    print(f"Loaded {len(docs)} transcript(s)")
    return docs

def load_documents(source: str, source_type: str):
    """
    MASTER LOADER — routes to correct loader based on source_type
    source_type options: 'pdf', 'txt', 'directory', 'url', 'youtube'
    """
    loaders = {
        "pdf"       : load_pdf,
        "txt"       : load_txt,
        "directory" : load_directory,
        "url"       : load_web_url,
        "youtube"   : load_youtube
    }
    source_type = source_type.strip().lower()
    if source_type not in loaders:
        raise ValueError(f"Invalid source_type '{source_type}'. Choose from: {list(loaders.keys())}")
    return loaders[source_type](source)


# =============================================================================
# SECTION 3 — TEXT SPLITTING / CHUNKING
# Two-stage chunking: structural then semantic
# Stage 1 → RecursiveCharacterTextSplitter splits on paragraphs → sentences → words
# Stage 2 → SemanticChunker splits where topic/meaning changes
# =============================================================================

def chunk_documents(documents: list, embeddings):
    """Two-stage chunking: structure-based then semantics-based"""

    # Stage 1 — structural split
    structural_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )
    structural_chunks = structural_splitter.split_documents(documents)
    print(f"Stage 1 (Structural): {len(structural_chunks)} chunks")

    # Stage 2 — semantic split to respect topic boundaries
    semantic_splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=85
    )
    semantic_chunks = semantic_splitter.split_documents(structural_chunks)
    print(f"Stage 2 (Semantic):   {len(semantic_chunks)} chunks")

    return semantic_chunks


# =============================================================================
# SECTION 4 — EMBEDDING MODEL
# BAAI/bge-base-en-v1.5 converts text chunks into 768-dimensional vectors
# Runs locally — no API key needed
# =============================================================================

def get_embeddings():
    """Load BAAI/bge-base-en-v1.5 embedding model locally"""
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    print("Embedding model ready")
    return embeddings


# =============================================================================
# SECTION 5 — VECTOR STORE (ChromaDB)
# Stores embedded chunks on disk for fast similarity search
# =============================================================================

CHROMA_DB_PATH = "./chroma_db"

def build_vectorstore(chunks: list, embeddings):
    """Embed chunks and store in ChromaDB — first time use"""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB")
    return vectorstore

def load_existing_vectorstore(embeddings):
    """Load already saved ChromaDB from disk — skips re-embedding"""
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )
    print("Loaded existing ChromaDB from disk")
    return vectorstore


# =============================================================================
# SECTION 6 — RETRIEVER (MMR)
# MMR — Maximal Marginal Relevance
# Balances relevance with diversity to avoid returning duplicate chunks
# fetch_k=10 candidates → MMR selects best k=4
# lambda_mult=0.7 → 70% relevance, 30% diversity
# =============================================================================

def get_retriever(vectorstore):
    """Create MMR retriever — diverse and relevant chunk selection"""
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k"          : 4,
            "fetch_k"    : 10,
            "lambda_mult": 0.7
        }
    )
    print("MMR Retriever ready")
    return retriever


# =============================================================================
# SECTION 7 — LLM
# Llama3.3-70B via Groq API — free, fast, no GPU needed
# =============================================================================

def get_llm():
    """Load Llama3.3-70B via Groq API — free and fast"""
    print("Loading LLM...")
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.3,
        max_tokens=512
    )
    print("LLM ready")
    return llm


# =============================================================================
# SECTION 8 — RAG CHAIN (LCEL)
# Wires everything together using LangChain Expression Language
# Flow: Question → Retriever → Prompt → LLM → Answer
# =============================================================================

RAG_PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question strictly based on the context below.
If the answer is not in the context, say "I don't have enough information to answer this."
Do not make up any information.

Context:
{context}

Question:
{question}

Answer:
"""

def format_docs(docs):
    """Combine retrieved chunks into a single context string"""
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(retriever, llm):
    """Build the complete LCEL RAG chain"""
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    rag_chain = (
        RunnableParallel({
            "context" : retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
        | StrOutputParser()
    )
    print("RAG Chain ready")
    return rag_chain


# =============================================================================
# SECTION 9 — MAIN PIPELINE RUNNER
# Calls all sections in order and returns ready-to-use RAG chain
# use_existing_db=True skips loading & embedding, reuses saved ChromaDB
# =============================================================================

def run_pipeline(source=None, source_type=None, use_existing_db=False):

    embeddings = get_embeddings()

    if use_existing_db:
        vectorstore = load_existing_vectorstore(embeddings)
    else:
        documents   = load_documents(source, source_type)
        chunks      = chunk_documents(documents, embeddings)
        vectorstore = build_vectorstore(chunks, embeddings)

    llm = get_llm()
    return build_rag_chain(get_retriever(vectorstore), llm)


# =============================================================================
# SECTION 10 — ENTRY POINT
# User picks source → pipeline runs → Q&A loop starts
# Type 'exit' to quit
# =============================================================================

if __name__ == "__main__":

    print("\n[1] Load New Source")
    print("[2] Use Existing ChromaDB")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "2":
        rag_chain = run_pipeline(use_existing_db=True)
    else:
        print("\n[1] PDF")
        print("[2] TXT")
        print("[3] Directory")
        print("[4] Web URL")
        print("[5] YouTube")
        src_choice = input("Enter 1-5: ").strip()

        src_map  = {"1":"pdf", "2":"txt", "3":"directory", "4":"url", "5":"youtube"}
        src_type = src_map.get(src_choice)

        if not src_type:
            print("Invalid choice!")
            exit()

        source    = input(f"Enter {src_type.upper()} path or URL: ").strip()
        rag_chain = run_pipeline(source=source, source_type=src_type)

    print("\nAsk questions. Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            answer = rag_chain.invoke(question)
            print(f"\nAnswer:\n{answer}\n")
        except Exception as e:
            print(f"Error: {e}")