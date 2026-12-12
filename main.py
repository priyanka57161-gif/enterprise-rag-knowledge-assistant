
from rag_pipeline import (
    load_documents,
    split_documents,
    create_vector_store,
    search_documents
)


def main():
    file_path = "sample_data/enterprise_knowledge.txt"

    print("Loading documents...")
    documents = load_documents(file_path)

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Creating vector database...")
    vector_store = create_vector_store(chunks)

    question = input("\nAsk a question: ")

    print("\nSearching relevant information...")
    results = search_documents(vector_store, question)

    print("\nRetrieved Information:")

    for index, document in enumerate(results, start=1):
        print(f"\nResult {index}:")
        print(document.page_content)


if __name__ == "__main__":
    main()
  
