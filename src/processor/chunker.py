"""
Text Chunker - Split documents into optimal-sized chunks for processing.
"""

import re
from typing import List, Dict, Optional


class TextChunker:
    """
    Splits text into overlapping chunks for better retrieval.
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: The text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries
        """
        if not text or not text.strip():
            return []
        
        # Clean text
        text = self._clean_text(text)
        
        # Split into paragraphs
        paragraphs = self._split_into_paragraphs(text)
        
        chunks = []
        current_chunk = ""
        chunk_start = 0
        
        for para in paragraphs:
            # If adding this paragraph would exceed chunk size
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append({
                    'text': current_chunk.strip(),
                    'start': chunk_start,
                    'end': chunk_start + len(current_chunk),
                    'metadata': metadata or {}
                })
                
                # Start new chunk with overlap
                overlap_text = current_chunk[-self.overlap:] if len(current_chunk) > self.overlap else current_chunk
                current_chunk = overlap_text + " " + para
                chunk_start = chunk_start + len(current_chunk) - len(overlap_text)
            else:
                current_chunk += " " + para
        
        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'start': chunk_start,
                'end': chunk_start + len(current_chunk),
                'metadata': metadata or {}
            })
        
        return chunks
    
    def chunk_by_sentences(self, text: str, max_sentences: int = 5,
                           overlap: int = 1) -> List[Dict]:
        """
        Split text into chunks based on sentence boundaries.
        """
        if not text:
            return []
        
        text = self._clean_text(text)
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        chunk_start = 0
        
        for i, sentence in enumerate(sentences):
            current_chunk.append(sentence)
            
            if len(current_chunk) >= max_sentences:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'start': chunk_start,
                    'end': chunk_start + len(chunk_text),
                    'metadata': {}
                })
                
                # Keep overlap sentences
                overlap_start = max(0, len(current_chunk) - overlap)
                current_chunk = current_chunk[overlap_start:]
                chunk_start += len(' '.join(current_chunk[:overlap_start]))
        
        # Last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start': chunk_start,
                'end': chunk_start + len(chunk_text),
                'metadata': {}
            })
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        return text.strip()
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split by double newlines or single newlines with significant content
        paragraphs = re.split(r'\n\s*\n|\n', text)
        
        # Filter empty paragraphs and clean
        return [p.strip() for p in paragraphs if p.strip()]
    
    def chunk_document(self, content: str, title: str = "", 
                       url: str = "", chunk_size: int = None) -> List[Dict]:
        """
        Full document chunking with metadata.
        """
        if chunk_size is None:
            chunk_size = self.chunk_size
        
        metadata = {
            'title': title,
            'url': url,
            'source': 'web'
        }
        
        # Use word-based chunking for better results
        words = content.split()
        
        chunks = []
        for i in range(0, len(words), chunk_size - self.overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunks.append({
                'text': chunk_text,
                'start': i,
                'end': i + len(chunk_words),
                'metadata': metadata.copy()
            })
            
            if i + chunk_size >= len(words):
                break
        
        return chunks


class SmartChunker(TextChunker):
    """
    Enhanced chunker that respects semantic boundaries.
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        super().__init__(chunk_size, overlap)
    
    def chunk_smart(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Intelligently chunk text by detecting topic shifts.
        """
        if not text:
            return []
        
        text = self._clean_text(text)
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        topic_threshold = 0.3  # Change in topic indicators
        
        for sentence in sentences:
            current_chunk.append(sentence)
            
            # Check if we should split (e.g., at headers or major transitions)
            should_split = (
                len(' '.join(current_chunk)) >= self.chunk_size or
                self._is_section_boundary(sentence)
            )
            
            if should_split:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'type': self._detect_chunk_type(chunk_text),
                    'metadata': metadata or {}
                })
                current_chunk = []
        
        # Final chunk
        if current_chunk:
            chunks.append({
                'text': ' '.join(current_chunk),
                'type': self._detect_chunk_type(' '.join(current_chunk)),
                'metadata': metadata or {}
            })
        
        return chunks
    
    def _is_section_boundary(self, sentence: str) -> bool:
        """Detect if sentence is a section boundary."""
        # Headers are usually short and end with colon or are title-case
        if len(sentence) < 100 and (sentence.endswith(':') or sentence.isupper()):
            return True
        
        # Transition phrases
        transition_phrases = [
            'however', 'furthermore', 'moreover', 'additionally',
            'in conclusion', 'to summarize', 'finally', 'firstly',
            'secondly', 'on the other hand', 'in contrast'
        ]
        
        sentence_lower = sentence.lower()
        return any(phrase in sentence_lower for phrase in transition_phrases)
    
    def _detect_chunk_type(self, text: str) -> str:
        """Detect the type of chunk."""
        text_lower = text.lower()
        
        if '?' in text:
            return 'qa'
        elif any(word in text_lower for word in ['step', 'how to', 'tutorial', 'guide']):
            return 'tutorial'
        elif any(word in text_lower for word in ['example', 'for instance', 'such as']):
            return 'example'
        elif any(word in text_lower for word in ['definition', 'means', 'refers to']):
            return 'definition'
        else:
            return 'general'
