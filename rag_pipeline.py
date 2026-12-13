from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

_tokenizer = None
_model = None


def load_documents(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    elif path.suffix.lower() == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError("Only PDF and TXT files are supported")

    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks):
    if not chunks:
        raise ValueError("No document chunks available")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embeddings)


def search_documents(vector_store, question, k=3):
    if not question.strip():
        raise ValueError("Question cannot be empty")

    return vector_store.similarity_search(question, k=k)


def generate_answer(question, documents):
    global _tokenizer, _model

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not documents:
        return "I don't know based on the provided documents."

    context = "\n".join(
        document.page_content for document in documents
    )

    if _tokenizer is None or _model is None:
        model_name = "google/flan-t5-small"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    prompt = (
        "Answer the question using only the context below. "
        "Do not add information from outside the context. "
        "If the answer is not available, say: "
        "I don't know based on the provided documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    inputs = _tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = _model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    return _tokenizer.decode(
        output[0],
        skip_special_tokens=True
    ).strip()
_generator = None
