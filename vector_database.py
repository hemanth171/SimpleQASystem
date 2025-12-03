import faiss
import numpy as np
import pickle
from typing import List, Tuple, Dict, Any
import os

class FAISSVectorDatabase:
    def __init__(self, dimension: int, index_type: str = "flat"):
        """Initialize FAISS vector database.
        
        Args:
            dimension: Dimension of embedding vectors
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
        """
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.documents = []  # Store original documents
        self.metadata = []   # Store metadata for each document
        
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index based on specified type."""
        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (dot product)
        elif self.index_type == "cosine":
            self.index = faiss.IndexFlatIP(self.dimension)  # Will normalize vectors
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.dimension)
            nlist = 100  # number of clusters
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        elif self.index_type == "hnsw":
            m = 16  # number of bi-directional links
            self.index = faiss.IndexHNSWFlat(self.dimension, m)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def add_documents(self, embeddings: np.ndarray, documents: List[str], 
                     metadata: List[Dict[str, Any]] = None):
        """Add documents and their embeddings to the database."""
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.dimension}")
        
        # Normalize embeddings for cosine similarity
        if self.index_type == "cosine":
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        # Train index if needed (for IVF)
        if self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(embeddings)
        
        # Add embeddings to index
        self.index.add(embeddings.astype(np.float32))
        
        # Store documents and metadata
        self.documents.extend(documents)
        if metadata is None:
            metadata = [{"id": len(self.documents) + i} for i in range(len(documents))]
        self.metadata.extend(metadata)
    
    def search(self, query_embedding: np.ndarray, k: int = 5, 
               return_scores: bool = True) -> Tuple[List[str], List[float], List[Dict[str, Any]]]:
        """Search for similar documents."""
        # Ensure query embedding is 2D
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize query embedding for cosine similarity
        if self.index_type == "cosine":
            query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype(np.float32), k)
        
        # Get results
        results_docs = [self.documents[idx] for idx in indices[0] if idx < len(self.documents)]
        results_metadata = [self.metadata[idx] for idx in indices[0] if idx < len(self.metadata)]
        results_scores = scores[0].tolist() if return_scores else []
        
        return results_docs, results_scores, results_metadata
    
    def save_index(self, filepath: str):
        """Save the FAISS index and associated data."""
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.faiss")
        
        # Save documents and metadata
        data = {
            "documents": self.documents,
            "metadata": self.metadata,
            "dimension": self.dimension,
            "index_type": self.index_type
        }
        with open(f"{filepath}.pkl", "wb") as f:
            pickle.dump(data, f)
    
    def load_index(self, filepath: str):
        """Load the FAISS index and associated data."""
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.faiss")
        
        # Load documents and metadata
        with open(f"{filepath}.pkl", "rb") as f:
            data = pickle.load(f)
        
        self.documents = data["documents"]
        self.metadata = data["metadata"]
        self.dimension = data["dimension"]
        self.index_type = data["index_type"]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database."""
        return {
            "total_documents": len(self.documents),
            "index_type": self.index_type,
            "dimension": self.dimension,
            "is_trained": getattr(self.index, 'is_trained', True)
        }