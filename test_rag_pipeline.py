import json
import pytest
from unittest.mock import patch

from langchain_core.documents import Document

from rag_pipeline import (
    load_documents,
    split_documents,
    search_documents,
    generate_answer
)

from evaluate_rag import (
    load_golden_dataset,
    evaluate_retrieval
)

from ontology_queries import (
    load_ontology,
    get_employees,
    get_failed_transactions,
    get_support_tickets,
    get_restricted_documents
)


def create_test_ontology(tmp_path):
    ontology_file = tmp_path / "test_ontology.ttl"

    ontology_file.write_text("""
        @prefix ex: <http://example.org/enterprise#> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .

        ex:Employee a owl:Class .
        ex:PaymentTransaction a owl:Class .
        ex:SupportTicket a owl:Class .
        ex:EnterpriseDocument a owl:Class .

        ex:employee001 a ex:Employee ;
            ex:employeeName "Test Employee" .

        ex:transaction001 a ex:PaymentTransaction ;
            ex:transactionStatus "Failed - Review Required" .

        ex:ticket001 a ex:SupportTicket ;
            ex:ticketStatus "Open" .

        ex:document001 a ex:EnterpriseDocument ;
            ex:documentAccess "Authorized Users Only" .
    """, encoding="utf-8")

    return ontology_file


# RAG DOCUMENT TESTS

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


# AI ANSWER TESTS

def test_generate_answer():
    documents = [
        Document(
            page_content=(
                "Employee onboarding includes document "
                "verification and account creation."
            )
        )
    ]

    fake_generator = [
        {"generated_text": "Onboarding includes document verification."}
    ]

    with patch("rag_pipeline._generator", None):
        with patch(
            "rag_pipeline.pipeline",
            return_value=lambda prompt, **kwargs: fake_generator
        ):
            answer = generate_answer(
                "What is employee onboarding?",
                documents
            )

    assert "document verification" in answer


def test_generate_answer_empty_question():
    with pytest.raises(ValueError):
        generate_answer("   ", [])


def test_generate_answer_without_documents():
    answer = generate_answer(
        "What is onboarding?",
        []
    )

    assert answer == (
        "I don't know based on the provided documents."
    )


# GOLDEN DATASET TESTS

def test_load_golden_dataset(tmp_path):
    dataset_path = tmp_path / "golden_dataset.json"

    sample_data = [
        {
            "question": "What does onboarding include?",
            "expected_text": "document verification"
        }
    ]

    dataset_path.write_text(
        json.dumps(sample_data),
        encoding="utf-8"
    )

    dataset = load_golden_dataset(str(dataset_path))

    assert len(dataset) == 1
    assert dataset[0]["expected_text"] == "document verification"


def test_golden_dataset_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_golden_dataset("missing_dataset.json")


def test_evaluate_retrieval():
    class FakeVectorStore:
        def similarity_search(self, question, k):
            return [
                Document(
                    page_content="Employee onboarding includes document verification."
                )
            ]

    dataset = [
        {
            "question": "What does onboarding include?",
            "expected_text": "document verification"
        }
    ]

    results = evaluate_retrieval(
        FakeVectorStore(),
        dataset
    )

    assert len(results) == 1
    assert results[0]["passed"] is True


def test_evaluate_retrieval_failure():
    class FakeVectorStore:
        def similarity_search(self, question, k):
            return [
                Document(page_content="Payment processing information.")
            ]

    dataset = [
        {
            "question": "What does onboarding include?",
            "expected_text": "document verification"
        }
    ]

    results = evaluate_retrieval(
        FakeVectorStore(),
        dataset
    )

    assert results[0]["passed"] is False


# OWL / RDF ONTOLOGY TESTS

def test_load_ontology(tmp_path):
    ontology_file = create_test_ontology(tmp_path)

    graph = load_ontology(str(ontology_file))

    assert len(graph) > 0


def test_ontology_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_ontology("missing_ontology.ttl")


# SPARQL QUERY TESTS

def test_get_employees(tmp_path):
    ontology_file = create_test_ontology(tmp_path)
    graph = load_ontology(str(ontology_file))

    results = get_employees(graph)

    assert len(results) == 1
    assert str(results[0][1]) == "Test Employee"


def test_get_failed_transactions(tmp_path):
    ontology_file = create_test_ontology(tmp_path)
    graph = load_ontology(str(ontology_file))

    results = get_failed_transactions(graph)

    assert len(results) == 1
    assert "Failed" in str(results[0][1])


def test_get_support_tickets(tmp_path):
    ontology_file = create_test_ontology(tmp_path)
    graph = load_ontology(str(ontology_file))

    results = get_support_tickets(graph)

    assert len(results) == 1
    assert str(results[0][1]) == "Open"


def test_get_restricted_documents(tmp_path):
    ontology_file = create_test_ontology(tmp_path)
    graph = load_ontology(str(ontology_file))

    results = get_restricted_documents(graph)

    assert len(results) == 1
    assert "Authorized Users Only" in str(results[0][1])
    
