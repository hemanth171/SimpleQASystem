import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
import torch

class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize with sentence transformer model."""
        self.model = SentenceTransformer(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=False,
            show_progress_bar=True,
            batch_size=32
        )
        return embeddings
    
    def encode_single_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        embedding = self.model.encode(text, convert_to_tensor=False)
        return embedding
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings from this model."""
        return self.model.get_sentence_embedding_dimension()
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray, 
                           metric: str = "cosine") -> float:
        """Calculate similarity between two embeddings."""
        if metric == "cosine":
            return np.dot(embedding1, embedding2) / (
                np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
            )
        elif metric == "dot_product":
            return np.dot(embedding1, embedding2)
        elif metric == "euclidean":
            return -np.linalg.norm(embedding1 - embedding2)
        else:
            raise ValueError(f"Unsupported similarity metric: {metric}")
    
    def batch_similarity(self, query_embedding: np.ndarray, 
                        doc_embeddings: np.ndarray, metric: str = "cosine") -> np.ndarray:
        """Calculate similarity between query and multiple document embeddings."""
        if metric == "cosine":
            query_norm = np.linalg.norm(query_embedding)
            doc_norms = np.linalg.norm(doc_embeddings, axis=1)
            similarities = np.dot(doc_embeddings, query_embedding) / (doc_norms * query_norm)
        elif metric == "dot_product":
            similarities = np.dot(doc_embeddings, query_embedding)
        elif metric == "euclidean":
            similarities = -np.linalg.norm(doc_embeddings - query_embedding, axis=1)
        else:
            raise ValueError(f"Unsupported similarity metric: {metric}")
        
        return similarities