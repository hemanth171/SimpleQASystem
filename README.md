# Dense Retriever + Simple QA System

A comprehensive implementation of a dense retrieval system combined with a question-answering capability using semantic embeddings and vector databases.

## 🎯 Features

- **Multiple Chunking Strategies**: Sliding window, sentence-level, paragraph-level, and semantic chunking
- **Dense Retrieval**: Using sentence transformers for generating embeddings
- **Vector Database**: FAISS-based indexing with multiple similarity metrics
- **Question Answering**: Extractive and summarization-based answer generation
- **Flexible Configuration**: Support for different embedding models and index types

## 📋 Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

### Key Dependencies
- `sentence-transformers`: For generating text embeddings
- `faiss-cpu`: Vector database for similarity search
- `langchain`: Framework for building AI applications
- `nltk`: Natural language processing utilities

## 🚀 Quick Start

```python
from qa_system import SimpleQASystem

# Initialize the QA system
qa_system = SimpleQASystem(
    model_name="all-MiniLM-L6-v2",
    index_type="cosine",
    similarity_metric="cosine"
)

# Add documents
documents = [
    "Machine learning is a subset of AI...",
    "Deep learning uses neural networks...",
    "Natural language processing helps computers understand text..."
]

qa_system.add_documents(
    documents=documents,
    chunking_strategy="semantic",
    max_chunk_size=512
)

# Ask questions
result = qa_system.answer_question("What is machine learning?")
print(f"Answer: {result['answer']}")
print(f"Confidence: {result['confidence']}")
```

## 📁 Project Structure

```
SimpleQASystem/
├── requirements.txt           # Project dependencies
├── chunking_strategies.py     # Document chunking implementations
├── embeddings.py             # Embedding generation with sentence transformers
├── vector_database.py        # FAISS vector database wrapper
├── dense_retriever.py        # Dense retrieval implementation
├── qa_system.py              # Main QA system combining all components
├── example_usage.py          # Comprehensive demo and examples
└── README.md                 # This file
```

## 🔧 Components

### 1. Document Chunking (`chunking_strategies.py`)
- **Sliding Window**: Overlapping chunks with configurable window size
- **Sentence Level**: Groups of sentences with maximum sentence limits
- **Paragraph Level**: Natural paragraph boundaries
- **Semantic**: Intelligent chunking based on content and size constraints

### 2. Embeddings (`embeddings.py`)
- Sentence transformer model integration
- Batch embedding generation
- Multiple similarity metrics (cosine, dot product, euclidean)
- GPU acceleration support

### 3. Vector Database (`vector_database.py`)
- FAISS-based vector storage and retrieval
- Multiple index types (flat, IVF, HNSW)
- Efficient similarity search
- Save/load functionality

### 4. Dense Retriever (`dense_retriever.py`)
- Combines chunking, embedding, and vector search
- Document-chunk mapping and metadata management
- Flexible retrieval with scoring
- Support for both chunk-level and document-level retrieval

### 5. QA System (`qa_system.py`)
- Extractive question answering
- Confidence scoring
- Supporting evidence tracking
- Batch question processing

## 🎮 Usage Examples

### Different Chunking Strategies

```python
# Semantic chunking (recommended)
qa_system.add_documents(
    documents=docs,
    chunking_strategy="semantic",
    max_chunk_size=512
)

# Sliding window chunking
qa_system.add_documents(
    documents=docs,
    chunking_strategy="sliding_window",
    window_size=200,
    overlap=50
)

# Sentence-level chunking
qa_system.add_documents(
    documents=docs,
    chunking_strategy="sentence_level",
    max_sentences=3
)
```

### Question Answering

```python
# Single question
result = qa_system.answer_question(
    question="What is deep learning?",
    k=5,  # Retrieve top 5 chunks
    answer_strategy="extractive"
)

# Batch questions
questions = ["What is AI?", "How does ML work?"]
results = qa_system.batch_answer(questions)
```

### Save and Load System

```python
# Save the trained system
qa_system.save_system("my_qa_system")

# Load in a new session
new_qa_system = SimpleQASystem()
new_qa_system.load_system("my_qa_system")
```

## 🧪 Running the Demo

Execute the comprehensive example:

```bash
python example_usage.py
```

This will demonstrate:
- System initialization and document indexing
- Multiple question answering examples
- Different chunking strategies comparison
- Save/load functionality testing
- Performance statistics

## ⚙️ Configuration Options

### Embedding Models
- `all-MiniLM-L6-v2` (default): Fast and efficient
- `all-mpnet-base-v2`: Higher quality, slower
- `distilbert-base-nli-mean-tokens`: Lightweight option

### Vector Database Types
- `cosine`: Cosine similarity (recommended)
- `flat`: Exact search with dot product
- `ivf`: Inverted file index for large datasets
- `hnsw`: Hierarchical navigable small world graphs

### Similarity Metrics
- `cosine`: Normalized dot product
- `dot_product`: Raw dot product
- `euclidean`: L2 distance (negative for ranking)

## 📊 Performance Considerations

- **Chunk Size**: Balance between context and precision (256-512 tokens recommended)
- **Retrieval K**: More chunks provide better context but may introduce noise
- **Model Selection**: Larger models provide better quality but slower inference
- **Index Type**: Choose based on dataset size and query latency requirements

## 🔮 Future Enhancements

- Integration with transformer-based answer generation (T5, BART)
- Support for multi-modal retrieval (text + images)
- Advanced reranking mechanisms
- Hybrid sparse + dense retrieval
- Real-time index updates
- Multi-language support

## 📚 Learning Outcomes

After working with this project, you'll understand:

- **Dense Retrieval**: How semantic embeddings enable meaning-based search
- **Vector Databases**: Efficient similarity search at scale
- **Embedding Spaces**: How text is represented in high-dimensional space
- **Chunking Strategies**: Different approaches to breaking down documents
- **QA Pipelines**: Combining retrieval with answer extraction

This implementation provides a solid foundation for building more sophisticated retrieval-augmented generation (RAG) systems.