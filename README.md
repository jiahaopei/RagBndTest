# RagBndTest

A RAG (Retrieval-Augmented Generation) implementation using local directories as the knowledge base.

## Features

- **Local Knowledge Base**: Load documents from local directories (TXT, MD, PDF, DOCX)
- **Vector Storage**: Support for FAISS and ChromaDB
- **Flexible Retrieval**: Similarity search with optional MMR for diversity
- **LLM Integration**: OpenAI API integration for generation
- **Configurable**: Environment-based configuration with support for YAML files
- **Streaming**: Optional streaming output support

## Installation

### Clone the repository

```bash
git clone git@github.com:jiahaopei/RagBndTest.git
cd RagBndTest
```

### Install dependencies

```bash
pip install -r requirements.txt
```

Or with pip in editable mode:

```bash
pip install -e .
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# OpenAI API Key (required)
OPENAI_API_KEY=your_openai_api_key

# Document settings
DOCS_DIR=data/docs
DOCS_RECURSIVE=true
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Vector store settings
VECTOR_STORE_TYPE=faiss
VECTOR_STORE_PATH=data/vector_store
EMBEDDING_MODEL=text-embedding-ada-002

# Retriever settings
RETRIEVER_K=4
RETRIEVER_FETCH_K=20
USE_MMR=false

# LLM settings
LLM_MODEL=gpt-3.5-turbo
LLM_TEMPERATURE=0.7
LLM_STREAMING=false
```

### YAML Configuration

Alternatively, use a YAML configuration file:

```yaml
document_loader:
  directory: data/docs
  recursive: true
  chunk_size: 1000
  chunk_overlap: 200

vector_store:
  type: faiss
  store_path: data/vector_store
  embedding_model: text-embedding-ada-002

retriever:
  search_k: 4
  fetch_k: 20
  use_mmr: false

llm:
  model: gpt-3.5-turbo
  temperature: 0.7
  streaming: false
```

## Usage

### Basic Usage

```python
from ragbndtest import RAG

# Initialize RAG
rag = RAG()

# Initialize components
rag.initialize()

# Index documents from configured directory
rag.index_documents()

# Query the system
response = rag.query("What is the main topic of the documents?")
print(response)
```

### Using Configuration

```python
from ragbndtest import RAG, RAGConfig

# Create custom configuration
config = RAGConfig.from_env(".env")
config.validate_config()

# Initialize RAG with config
rag = RAG(config)
rag.initialize()
rag.index_documents()

# Query
response = rag.query("Your question here")
print(response)
```

### Streaming Output

```python
from ragbndtest import RAG, RAGConfig
import os

# Enable streaming in config
os.environ["LLM_STREAMING"] = "true"
rag = RAG()
rag.initialize()
rag.index_documents()

# Query with streaming
for chunk in rag.query_stream("Your question here"):
    print(chunk, end="", flush=True)
print()
```

### Loading and Saving Index

```python
from ragbndtest import RAG

# Create and index documents
rag = RAG()
rag.initialize()
rag.index_documents()

# Save index (automatic if VECTOR_STORE_PATH is set)
rag.vector_store.save("path/to/save")

# Later, load the index without re-indexing
rag = RAG()
rag.initialize()
rag.vector_store.load("path/to/save")
```

### Adding Documents Dynamically

```python
from ragbndtest import RAG, load_documents

# Load initial documents
rag = RAG()
rag.initialize()
rag.index_documents()

# Add new documents later
new_docs = load_documents("path/to/new/docs")
rag.add_documents(new_docs)
```

## Project Structure

```
RagBndTest/
├── src/
│   └── ragbndtest/
│       ├── __init__.py
│       ├── rag.py              # Main RAG implementation
│       ├── config.py           # Configuration management
│       ├── document_loader.py  # Document loading from local directory
│       ├── vector_store.py     # Vector store (FAISS/ChromaDB)
│       ├── retriever.py        # Document retrieval
│       └── llm.py              # LLM integration
├── data/
│   ├── docs/                   # Knowledge base documents
│   └── vector_store/           # Persistent vector store
├── tests/                     # Tests
├── requirements.txt           # Python dependencies
├── pyproject.toml            # Project metadata
├── .env                       # Environment configuration
└── README.md                  # This file
```

## Supported File Formats

- `.txt` - Plain text files
- `.md` - Markdown files
- `.pdf` - PDF documents
- `.docx` - Microsoft Word documents

## API Reference

### Core Classes

- **`RAG`**: Main RAG class combining all components
- **`RAGConfig`**: Configuration management
- **`LocalDirectoryLoader`**: Load documents from local directory
- **`VectorStore`**: FAISS vector store
- **`ChromaVectorStore`**: ChromaDB vector store
- **`RAGRetriever`**: Document retrieval
- **`RAGGenerator`**: LLM-based response generation
- **`StreamingRAGGenerator`**: Streaming response generation
- **`RAGChain`**: Complete RAG pipeline

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
