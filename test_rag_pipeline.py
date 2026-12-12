
import pytest

from rag_pipeline import (
    load_documents,
    split_documents,
    search_documents
)


def test_load_text_document(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Enterprise RAG knowledge assistant",
        encoding="utf-8"
    )

    documents = load_documents(str(file_path))

    assert len(documents) == 1
    assert "Enterprise RAG" in documents[0].page_content


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_documents("missing.txt")


def test_unsupported_file(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("name,value", encoding="utf-8")

    with pytest.raises(ValueError):
        load_documents(str(file_path))


def test_split_documents():
    from langchain_core.documents import Document

    documents = [
        Document(page_content="Enterprise knowledge " * 100)
    ]

    chunks = split_documents(documents)

    assert len(chunks) > 1
    assert all(chunk.page_content for chunk in chunks)


def test_search_documents():
    class FakeVectorStore:
        def similarity_search(self, question, k):
            return ["Retrieved document"]

    results = search_documents(
        FakeVectorStore(),
        "employee onboarding"
    )

    assert results == ["Retrieved document"]


def test_empty_search_question():
    class FakeVectorStore:
        def similarity_search(self, question, k):
            return []

    with pytest.raises(ValueError):
        search_documents(FakeVectorStore(), "   ")
      
