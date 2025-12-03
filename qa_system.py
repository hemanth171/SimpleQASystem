from typing import List, Dict, Any, Optional
from dense_retriever import DenseRetriever
import re

class SimpleQASystem:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 index_type: str = "cosine", similarity_metric: str = "cosine"):
        """Initialize Simple QA System with dense retriever.
        
        Args:
            model_name: Sentence transformer model name
            index_type: FAISS index type
            similarity_metric: Similarity metric for retrieval
        """
        self.retriever = DenseRetriever(model_name, index_type, similarity_metric)
    
    def add_documents(self, documents: List[str], doc_ids: Optional[List[str]] = None,
                     chunking_strategy: str = "semantic", **chunking_kwargs):
        """Add documents to the QA system."""
        self.retriever.add_documents(documents, doc_ids, chunking_strategy, **chunking_kwargs)
    
    def answer_question(self, question: str, k: int = 3, 
                       answer_strategy: str = "extractive") -> Dict[str, Any]:
        """Answer a question using retrieved context.
        
        Args:
            question: Question to answer
            k: Number of chunks to retrieve
            answer_strategy: Strategy for answering ('extractive', 'summarization')
            
        Returns:
            Dictionary containing answer, confidence, and supporting evidence
        """
        # Retrieve relevant chunks
        retrieval_results = self.retriever.retrieve(question, k=k, return_chunks=True)
        
        if not retrieval_results["results"]:
            return {
                "question": question,
                "answer": "No relevant information found.",
                "confidence": 0.0,
                "supporting_evidence": [],
                "retrieval_results": retrieval_results
            }
        
        # Extract context from retrieved chunks
        context_chunks = []
        evidence = []
        
        for result in retrieval_results["results"]:
            context_chunks.append(result["content"])
            evidence.append({
                "text": result["content"],
                "score": result["score"],
                "doc_id": result["doc_id"],
                "chunk_id": result["chunk_id"]
            })
        
        # Combine context
        combined_context = " ".join(context_chunks)
        
        if answer_strategy == "extractive":
            answer, confidence = self._extractive_answer(question, combined_context, context_chunks)
        elif answer_strategy == "summarization":
            answer, confidence = self._summarization_answer(question, combined_context)
        else:
            raise ValueError(f"Unknown answer strategy: {answer_strategy}")
        
        return {
            "question": question,
            "answer": answer,
            "confidence": confidence,
            "supporting_evidence": evidence,
            "context": combined_context,
            "retrieval_results": retrieval_results
        }
    
    def _extractive_answer(self, question: str, context: str, 
                          chunks: List[str]) -> tuple[str, float]:
        """Simple extractive answering using keyword matching and sentence selection."""
        # Tokenize question to extract key terms
        question_lower = question.lower()
        question_words = set(re.findall(r'\w+', question_lower))
        
        # Remove common stop words
        stop_words = {'what', 'when', 'where', 'who', 'why', 'how', 'is', 'are', 'was', 'were',
                     'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
                     'with', 'by', 'about', 'through', 'during', 'before', 'after'}
        question_keywords = question_words - stop_words
        
        best_sentences = []
        
        # Score sentences in each chunk
        for chunk in chunks:
            sentences = self._split_into_sentences(chunk)
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                sentence_words = set(re.findall(r'\w+', sentence_lower))
                
                # Calculate overlap score
                overlap = len(question_keywords.intersection(sentence_words))
                score = overlap / max(len(question_keywords), 1)
                
                if score > 0:
                    best_sentences.append((sentence, score))
        
        if not best_sentences:
            # Fallback to first sentence of first chunk
            first_chunk = chunks[0] if chunks else ""
            first_sentences = self._split_into_sentences(first_chunk)
            return first_sentences[0] if first_sentences else "No answer found.", 0.1
        
        # Sort by score and return best sentence
        best_sentences.sort(key=lambda x: x[1], reverse=True)
        best_sentence, best_score = best_sentences[0]
        
        # Confidence based on score and question type
        confidence = min(best_score * 0.8 + 0.2, 1.0)
        
        return best_sentence.strip(), confidence
    
    def _summarization_answer(self, question: str, context: str) -> tuple[str, float]:
        """Simple summarization-based answering (rule-based)."""
        # This is a simple implementation - in practice, you'd use a language model
        sentences = self._split_into_sentences(context)
        
        if not sentences:
            return "No answer found.", 0.0
        
        # For simplicity, return the most relevant sentence (similar to extractive)
        question_lower = question.lower()
        question_words = set(re.findall(r'\w+', question_lower))
        
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences[:5]:  # Consider only first 5 sentences
            sentence_lower = sentence.lower()
            sentence_words = set(re.findall(r'\w+', sentence_lower))
            
            overlap = len(question_words.intersection(sentence_words))
            score = overlap / max(len(question_words), 1)
            
            if score > best_score:
                best_score = score
                best_sentence = sentence
        
        if not best_sentence:
            best_sentence = sentences[0]
            best_score = 0.1
        
        confidence = min(best_score * 0.7 + 0.1, 1.0)
        return best_sentence.strip(), confidence
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using simple regex."""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def batch_answer(self, questions: List[str], k: int = 3, 
                    answer_strategy: str = "extractive") -> List[Dict[str, Any]]:
        """Answer multiple questions."""
        return [self.answer_question(q, k, answer_strategy) for q in questions]
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        return self.retriever.get_retriever_stats()
    
    def save_system(self, filepath: str):
        """Save the QA system state."""
        self.retriever.save_retriever(filepath)
    
    def load_system(self, filepath: str):
        """Load the QA system state."""
        self.retriever.load_retriever(filepath)