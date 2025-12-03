import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from embeddings import EmbeddingGenerator
from vector_database import FAISSVectorDatabase
from chunking_strategies import DocumentChunker

class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 index_type: str = "cosine", similarity_metric: str = "cosine"):
        """Initialize Dense Retriever with embedding model and vector database.
        
        Args:
            model_name: Sentence transformer model name
            index_type: FAISS index type ('flat', 'cosine', 'ivf', 'hnsw')
            similarity_metric: Similarity metric ('cosine', 'dot_product', 'euclidean')
        """
        self.embedding_generator = EmbeddingGenerator(model_name)
        self.similarity_metric = similarity_metric
        
        # Initialize vector database
        embedding_dim = self.embedding_generator.get_embedding_dimension()
        self.vector_db = FAISSVectorDatabase(embedding_dim, index_type)
        
        # Initialize document chunker
        self.chunker = DocumentChunker()
        
        # Store original documents and their chunk mappings
        self.document_chunk_mapping = {}
        self.chunk_to_doc_mapping = {}
        
    def add_documents(self, documents: List[str], doc_ids: Optional[List[str]] = None,
                     chunking_strategy: str = "semantic", **chunking_kwargs):
        """Add documents to the retriever with specified chunking strategy.
        
        Args:
            documents: List of document texts
            doc_ids: Optional list of document IDs
            chunking_strategy: Strategy for chunking ('sliding_window', 'sentence_level', 
                             'paragraph_level', 'semantic')
            **chunking_kwargs: Additional arguments for chunking strategy
        """
        if doc_ids is None:
            doc_ids = [f"doc_{i}" for i in range(len(documents))]
        
        all_chunks = []
        chunk_metadata = []
        
        for doc_idx, (doc_id, document) in enumerate(zip(doc_ids, documents)):
            # Apply chunking strategy
            if chunking_strategy == "sliding_window":
                chunks = self.chunker.sliding_window_chunking(document, **chunking_kwargs)
            elif chunking_strategy == "sentence_level":
                chunks = self.chunker.sentence_level_chunking(document, **chunking_kwargs)
            elif chunking_strategy == "paragraph_level":
                chunks = self.chunker.paragraph_level_chunking(document)
            elif chunking_strategy == "semantic":
                chunks = self.chunker.semantic_chunking(document, **chunking_kwargs)
            else:
                raise ValueError(f"Unknown chunking strategy: {chunking_strategy}")
            
            # Store document-chunk mapping
            chunk_start_idx = len(all_chunks)
            chunk_end_idx = chunk_start_idx + len(chunks)
            
            self.document_chunk_mapping[doc_id] = {
                "original_text": document,
                "chunk_indices": list(range(chunk_start_idx, chunk_end_idx)),
                "chunks": chunks
            }
            
            # Create chunk metadata
            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{chunk_idx}"
                metadata = {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "chunk_index": chunk_idx,
                    "global_chunk_index": len(all_chunks),
                    "chunk_text": chunk
                }
                chunk_metadata.append(metadata)
                self.chunk_to_doc_mapping[len(all_chunks)] = doc_id
                all_chunks.append(chunk)
        
        # Generate embeddings for all chunks
        embeddings = self.embedding_generator.encode_texts(all_chunks)
        
        # Add to vector database
        self.vector_db.add_documents(embeddings, all_chunks, chunk_metadata)
    
    def retrieve(self, query: str, k: int = 5, 
                return_chunks: bool = True) -> Dict[str, Any]:
        """Retrieve relevant documents/chunks for a query.
        
        Args:
            query: Search query
            k: Number of results to return
            return_chunks: If True, return individual chunks; if False, return full documents
            
        Returns:
            Dictionary containing retrieved results with scores and metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.encode_single_text(query)
        
        # Search vector database
        retrieved_chunks, scores, metadata = self.vector_db.search(
            query_embedding, k=k, return_scores=True
        )
        
        results = {
            "query": query,
            "results": []
        }
        
        if return_chunks:
            # Return individual chunks
            for chunk, score, meta in zip(retrieved_chunks, scores, metadata):
                result = {
                    "content": chunk,
                    "score": float(score),
                    "metadata": meta,
                    "doc_id": meta["doc_id"],
                    "chunk_id": meta["chunk_id"]
                }
                results["results"].append(result)
        else:
            # Return full documents (deduplicated)
            seen_docs = set()
            for chunk, score, meta in zip(retrieved_chunks, scores, metadata):
                doc_id = meta["doc_id"]
                if doc_id not in seen_docs:
                    doc_info = self.document_chunk_mapping[doc_id]
                    result = {
                        "content": doc_info["original_text"],
                        "score": float(score),
                        "doc_id": doc_id,
                        "relevant_chunk": chunk,
                        "chunk_metadata": meta
                    }
                    results["results"].append(result)
                    seen_docs.add(doc_id)
        
        return results
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a document by its ID."""
        return self.document_chunk_mapping.get(doc_id)
    
    def get_retriever_stats(self) -> Dict[str, Any]:
        """Get statistics about the retriever."""
        db_stats = self.vector_db.get_stats()
        retriever_stats = {
            "embedding_model": self.embedding_generator.model.get_sentence_embedding_dimension(),
            "similarity_metric": self.similarity_metric,
            "total_documents": len(self.document_chunk_mapping),
            "total_chunks": db_stats["total_documents"]
        }
        retriever_stats.update(db_stats)
        return retriever_stats
    
    def save_retriever(self, filepath: str):
        """Save the retriever state."""
        self.vector_db.save_index(filepath)
        
        # Save additional retriever data
        import pickle
        retriever_data = {
            "document_chunk_mapping": self.document_chunk_mapping,
            "chunk_to_doc_mapping": self.chunk_to_doc_mapping,
            "similarity_metric": self.similarity_metric,
            "model_name": self.embedding_generator.model._get_name()
        }
        
        with open(f"{filepath}_retriever.pkl", "wb") as f:
            pickle.dump(retriever_data, f)
    
    def load_retriever(self, filepath: str):
        """Load the retriever state."""
        self.vector_db.load_index(filepath)
        
        # Load additional retriever data
        import pickle
        with open(f"{filepath}_retriever.pkl", "rb") as f:
            retriever_data = pickle.load(f)
        
        self.document_chunk_mapping = retriever_data["document_chunk_mapping"]
        self.chunk_to_doc_mapping = retriever_data["chunk_to_doc_mapping"]
        self.similarity_metric = retriever_data["similarity_metric"]