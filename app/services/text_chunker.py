"""
Text chunking service for splitting documents into manageable chunks for RAG
"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    content: str
    chunk_index: int
    page_number: Optional[int] = None
    metadata: Optional[Dict] = None
    word_count: int = 0
    char_count: int = 0


class TextChunker:
    """Service for chunking text documents into manageable pieces for RAG."""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n\n"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        self.logger = logger
    
    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """
        Split text into chunks based on size and overlap.
        
        Args:
            text: The text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []
        
        # First, split by natural boundaries (paragraphs, sections)
        sections = self._split_by_sections(text)
        
        chunks = []
        chunk_index = 0
        
        for section in sections:
            section_chunks = self._chunk_section(section, chunk_index, metadata)
            chunks.extend(section_chunks)
            chunk_index += len(section_chunks)
        
        self.logger.info(
            "Text chunking completed",
            original_length=len(text),
            chunk_count=len(chunks),
            avg_chunk_size=sum(len(chunk.content) for chunk in chunks) // len(chunks) if chunks else 0
        )
        
        return chunks
    
    def _split_by_sections(self, text: str) -> List[str]:
        """Split text into sections based on natural boundaries."""
        # Split by page markers first
        page_sections = re.split(r'--- Page \d+ ---', text)
        
        sections = []
        for i, section in enumerate(page_sections):
            if section.strip():
                # Extract page number if available
                page_match = re.search(r'--- Page (\d+) ---', text)
                page_number = int(page_match.group(1)) if page_match else None
                
                # Further split by paragraphs
                paragraphs = section.split(self.separator)
                sections.extend([p.strip() for p in paragraphs if p.strip()])
        
        return sections
    
    def _chunk_section(self, section: str, start_index: int, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """Chunk a single section of text."""
        if len(section) <= self.chunk_size:
            return [self._create_chunk(section, start_index, metadata)]
        
        chunks = []
        current_index = start_index
        start = 0
        
        while start < len(section):
            # Find the end of the current chunk
            end = start + self.chunk_size
            
            if end >= len(section):
                # Last chunk
                chunk_text = section[start:]
            else:
                # Try to break at a sentence boundary
                chunk_text = self._find_sentence_boundary(section, start, end)
                end = start + len(chunk_text)
            
            # Create chunk
            chunk = self._create_chunk(chunk_text, current_index, metadata)
            chunks.append(chunk)
            
            # Move to next chunk with overlap
            start = end - self.chunk_overlap
            current_index += 1
            
            # Ensure we don't get stuck in infinite loop
            if start >= len(section):
                break
        
        return chunks
    
    def _find_sentence_boundary(self, text: str, start: int, target_end: int) -> str:
        """Find a good sentence boundary near the target end position."""
        # Look for sentence endings within a reasonable range
        search_start = max(start, target_end - 200)
        search_end = min(len(text), target_end + 200)
        
        # Common sentence endings
        sentence_endings = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
        
        for ending in sentence_endings:
            pos = text.rfind(ending, search_start, search_end)
            if pos != -1:
                return text[start:pos + 1]
        
        # If no sentence boundary found, just return the target chunk
        return text[start:target_end]
    
    def _create_chunk(self, content: str, chunk_index: int, metadata: Optional[Dict] = None) -> TextChunk:
        """Create a TextChunk object with the given content."""
        # Extract page number from content if present
        page_number = None
        page_match = re.search(r'--- Page (\d+) ---', content)
        if page_match:
            page_number = int(page_match.group(1))
            # Remove page marker from content
            content = re.sub(r'--- Page \d+ ---\n?', '', content)
        
        return TextChunk(
            content=content.strip(),
            chunk_index=chunk_index,
            page_number=page_number,
            metadata=metadata or {},
            word_count=len(content.split()),
            char_count=len(content)
        )
    
    def chunk_by_pages(self, pages: List[Dict]) -> List[TextChunk]:
        """
        Chunk text that's already organized by pages.
        
        Args:
            pages: List of dictionaries with 'page_number' and 'content' keys
            
        Returns:
            List of TextChunk objects
        """
        chunks = []
        chunk_index = 0
        
        for page in pages:
            page_number = page.get('page_number')
            content = page.get('content', '')
            
            if not content.strip():
                continue
            
            # Add page marker to content
            marked_content = f"--- Page {page_number} ---\n{content}"
            
            # Chunk this page
            page_chunks = self._chunk_section(marked_content, chunk_index, {'page_number': page_number})
            chunks.extend(page_chunks)
            chunk_index += len(page_chunks)
        
        return chunks
