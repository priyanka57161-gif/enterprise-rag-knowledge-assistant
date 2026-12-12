import json
from pathlib import Path

from rag_pipeline import (
    load_documents,
    split_documents,
    create_vector_store,
    search_documents
)


def load_golden_dataset(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_retrieval(vector_store, dataset):
    results = []

    for item in dataset:
        question = item["question"]
        expected_text = item["expected_text"]

        retrieved_documents = search_documents(
            vector_store,
            question,
            k=3
        )

        retrieved_text = " ".join(
            document.page_content
            for document in retrieved_documents
        )

        passed = expected_text.lower() in retrieved_text.lower()

        results.append({
            "question": question,
            "expected_text": expected_text,
            "passed": passed
        })

    return results


def main():
    document_path = "sample_data/enterprise_knowledge.txt"
    dataset_path = "evaluation/golden_dataset.json"

    print("Loading knowledge documents...")
    documents = load_documents(document_path)

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Creating vector database...")
    vector_store = create_vector_store(chunks)

    print("Loading golden dataset...")
    dataset = load_golden_dataset(dataset_path)

    print("\nRunning RAG retrieval evaluation...")
    results = evaluate_retrieval(vector_store, dataset)

    passed = sum(
        1 for result in results if result["passed"]
    )

    total = len(results)

    for index, result in enumerate(results, start=1):
        status = "PASS" if result["passed"] else "FAIL"

        print(f"\nTest {index}: {status}")
        print(f"Question: {result['question']}")
        print(f"Expected: {result['expected_text']}")

    print("\n================================")
    print("RAG EVALUATION SUMMARY")
    print("================================")
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")

    accuracy = (passed / total * 100) if total else 0

    print(f"Retrieval accuracy: {accuracy:.2f}%")

    if passed != total:
        raise SystemExit("RAG evaluation failed.")

    print("\nAll retrieval evaluation tests passed!")


if __name__ == "__main__":
    main()
  
