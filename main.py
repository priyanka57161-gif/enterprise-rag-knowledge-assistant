from rag_pipeline import (
    load_documents,
    split_documents,
    create_vector_store,
    search_documents,
    generate_answer
)


def main():
    file_path = "sample_data/enterprise_knowledge.txt"

    print("===================================")
    print(" Enterprise RAG Knowledge Assistant")
    print("===================================")

    print("\nLoading documents...")
    documents = load_documents(file_path)

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Creating vector database...")
    vector_store = create_vector_store(chunks)

    print("\nKnowledge assistant is ready!")

    while True:
        question = input(
            "\nAsk a question (type 'exit' to quit): "
        ).strip()

        if question.lower() == "exit":
            print("Thank you for using the assistant!")
            break

        if not question:
            print("Please enter a question.")
            continue

        print("\nSearching relevant information...")
        results = search_documents(vector_store, question)

        print("\nGenerating AI answer...")
        answer = generate_answer(question, results)

        print("\nAI Answer:")
        print(answer)

        print("\nRetrieved Sources:")
        for index, document in enumerate(results, start=1):
            print(f"\nSource {index}:")
            print(document.page_content)


if __name__ == "__main__":
    main()
    
