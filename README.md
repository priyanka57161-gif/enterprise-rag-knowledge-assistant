
# Enterprise RAG Knowledge Assistant

## Project Overview
An AI-powered Retrieval-Augmented Generation (RAG) application that answers questions using information from uploaded enterprise documents.

The application retrieves relevant document content through semantic search and generates answers using a local FLAN-T5 language model.

## Technologies Used
- Python
- LangChain
- FAISS
- Hugging Face Transformers
- Sentence Transformers
- FLAN-T5
- PyPDF
- Pytest
- GitHub Actions

## Key Features
- Load PDF and TXT documents.
- Split documents into smaller text chunks.
- Generate embeddings using Sentence Transformers.
- Store and search document embeddings using FAISS.
- Retrieve relevant information using semantic search.
- Generate context-based answers using FLAN-T5.
- Display retrieved source content.
- Validate functionality using automated tests.

## Project Structure
```text
enterprise-rag-knowledge-assistant/
│
├── main.py
├── rag_pipeline.py
├── test_rag_pipeline.py
├── requirements.txt
├── sample_data/
│   └── enterprise_knowledge.txt
├── .github/
│   └── workflows/
│       └── python-tests.yml
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanka57161-gif/enterprise-rag-knowledge-assistant.git
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python main.py
```

Ask questions when prompted. Type `exit` to quit.

## Run Automated Tests

```bash
pytest -v
```

## Testing
Automated tests cover document loading, file validation, text splitting, semantic search, and AI answer generation.

## Future Enhancements
- Add support for more document formats.
- Integrate additional enterprise knowledge sources.
- Improve retrieval and response evaluation.
- 
