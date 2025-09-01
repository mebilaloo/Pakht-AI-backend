"""
PDF processing service for extracting text and metadata
"""

import os
import fitz  # PyMuPDF
import pdfplumber
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import structlog
from app.core.logging import get_logger

logger = get_logger(__name__)


class PDFProcessor:
    """Service for processing PDF documents and extracting text and metadata."""
    
    def __init__(self):
        self.logger = logger
    
    def extract_text_and_metadata(self, file_path: str) -> Tuple[str, Dict, int]:
        """
        Extract text content and metadata from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Tuple of (text_content, metadata, page_count)
        """
        try:
            self.logger.info("Starting PDF processing", file_path=file_path)
            
            # Use PyMuPDF for metadata and page count
            doc = fitz.open(file_path)
            page_count = len(doc)
            
            # Extract metadata
            metadata = self._extract_metadata(doc)
            metadata["page_count"] = page_count
            
            # Use pdfplumber for better text extraction
            text_content = self._extract_text_with_pdfplumber(file_path)
            
            doc.close()
            
            self.logger.info(
                "PDF processing completed",
                file_path=file_path,
                page_count=page_count,
                text_length=len(text_content)
            )
            
            return text_content, metadata, page_count
            
        except Exception as e:
            self.logger.error("PDF processing failed", file_path=file_path, error=str(e))
            raise
    
    def _extract_metadata(self, doc: fitz.Document) -> Dict:
        """Extract metadata from PDF document."""
        metadata = {}
        
        try:
            # Get PDF metadata
            pdf_metadata = doc.metadata
            
            metadata.update({
                "title": pdf_metadata.get("title", ""),
                "author": pdf_metadata.get("author", ""),
                "subject": pdf_metadata.get("subject", ""),
                "creator": pdf_metadata.get("creator", ""),
                "producer": pdf_metadata.get("producer", ""),
                "creation_date": pdf_metadata.get("creationDate", ""),
                "modification_date": pdf_metadata.get("modDate", ""),
            })
            
        except Exception as e:
            self.logger.warning("Failed to extract PDF metadata", error=str(e))
        
        return metadata
    
    def _extract_text_with_pdfplumber(self, file_path: str) -> str:
        """Extract text content using pdfplumber for better accuracy."""
        text_content = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text_content.append(f"--- Page {page_num} ---\n{page_text}\n")
                    except Exception as e:
                        self.logger.warning(
                            "Failed to extract text from page",
                            page_num=page_num,
                            error=str(e)
                        )
                        continue
            
            return "\n".join(text_content)
            
        except Exception as e:
            self.logger.error("Failed to extract text with pdfplumber", error=str(e))
            raise
    
    def extract_text_by_pages(self, file_path: str) -> List[Dict]:
        """
        Extract text content organized by pages.
        
        Returns:
            List of dictionaries with page number and content
        """
        pages = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            pages.append({
                                "page_number": page_num,
                                "content": page_text.strip(),
                                "word_count": len(page_text.split())
                            })
                    except Exception as e:
                        self.logger.warning(
                            "Failed to extract text from page",
                            page_num=page_num,
                            error=str(e)
                        )
                        continue
            
            return pages
            
        except Exception as e:
            self.logger.error("Failed to extract text by pages", error=str(e))
            raise
    
    def validate_pdf(self, file_path: str) -> bool:
        """Validate if the file is a valid PDF."""
        try:
            if not os.path.exists(file_path):
                return False
            
            # Try to open with PyMuPDF
            doc = fitz.open(file_path)
            page_count = len(doc)
            doc.close()
            
            return page_count > 0
            
        except Exception as e:
            self.logger.warning("PDF validation failed", file_path=file_path, error=str(e))
            return False
