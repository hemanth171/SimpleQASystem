import re
from typing import List, Tuple
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt', quiet=True)

class DocumentChunker:
    def __init__(self):
        pass
    
    def sliding_window_chunking(self, text: str, window_size: int = 200, overlap: int = 50) -> List[str]:
        """Split text using sliding window approach with character-based chunks."""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), window_size - overlap):
            chunk_words = words[i:i + window_size]
            chunk = ' '.join(chunk_words)
            chunks.append(chunk)
            
            if i + window_size >= len(words):
                break
                
        return chunks
    
    def sentence_level_chunking(self, text: str, max_sentences: int = 3) -> List[str]:
        """Split text into chunks of multiple sentences."""
        sentences = sent_tokenize(text)
        chunks = []
        
        for i in range(0, len(sentences), max_sentences):
            chunk_sentences = sentences[i:i + max_sentences]
            chunk = ' '.join(chunk_sentences)
            chunks.append(chunk)
            
        return chunks
    
    def paragraph_level_chunking(self, text: str) -> List[str]:
        """Split text by paragraphs (double newlines)."""
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = [p.strip() for p in paragraphs if p.strip()]
        return chunks
    
    def semantic_chunking(self, text: str, max_chunk_size: int = 512) -> List[str]:
        """Combine sentence-level chunking with size constraints."""
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length <= max_chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
            
        return chunks