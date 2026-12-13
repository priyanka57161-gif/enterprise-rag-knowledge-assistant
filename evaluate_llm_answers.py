import json
import re
from pathlib import Path

from rag_pipeline import (
    load_documents,
    split_documents,
    create_vector_store,
    search_documents,
    generate_answer
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation" / "golden_dataset.json"
KNOWLEDGE_PATH = BASE_DIR / "sample_data" / "enterprise_knowledge.txt"


def words(text):
    return set(re.findall(r"\b[a-zA-Z0-9]+\b", text.lower()))


def evaluate_answer(answer, expected, context):
    answer_words = words(answer)
    expected_words = words(expected)
    context_words = words(context)

    reference_coverage = (
        len(answer_words & expected_words) / len(expected_words)
        if expected_words else 0
    )

    grounding = (
        len(answer_words & context_words) / len(answer_words)
        if answer_words else 0
    )

    return reference_coverage, grounding


def main():
    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    documents = load_documents(str(KNOWLEDGE_PATH))
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)

    total_reference = 0
    total_grounding = 0

    print("LLM Generated Answer Evaluation")
    print("=" * 40)

    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        expected = item["expected_text"]

        retrieved = search_documents(vector_store, question, k=3)
        answer = generate_answer(question, retrieved)

        context = "\n".join(
            document.page_content for document in retrieved
        )

        reference, grounding = evaluate_answer(
            answer, expected, context
        )

        total_reference += reference
        total_grounding += grounding

        print(f"\nTest {index}: {question}")
        print("Generated answer:", answer)
        print(f"Reference coverage: {reference:.2%}")
        print(f"Context grounding: {grounding:.2%}")

    count = len(dataset)

    if count:
        print("\n" + "=" * 40)
        print("Average Reference Coverage:",
              f"{total_reference / count:.2%}")
        print("Average Context Grounding:",
              f"{total_grounding / count:.2%}")
        print("Evaluation completed.")


if __name__ == "__main__":
    main()
