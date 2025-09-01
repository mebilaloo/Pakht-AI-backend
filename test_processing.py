"""
Test script to manually process a document and debug issues
"""

import os
import sys
from pathlib import Path

# Add the app directory to the Python path
sys.path.append(str(Path(__file__).parent / "app"))

from app.core.database import get_db, init_db
from app.models.document import Document
from app.services.pdf_processor import PDFProcessor
from app.services.text_chunker import TextChunker
from app.services.vector_store import VectorStore
from app.core.logging import get_logger

logger = get_logger(__name__)

def test_document_processing():
    """Test document processing manually."""
    try:
        # Initialize database
        init_db()
        
        # Get database session
        db = next(get_db())
        
        # Get the first document
        document = db.query(Document).filter(Document.id == 1).first()
        if not document:
            print("No document found with ID 1")
            return
        
        print(f"Processing document: {document.original_filename}")
        print(f"File path: {document.file_path}")
        print(f"File exists: {os.path.exists(document.file_path)}")
        
        # Initialize services
        pdf_processor = PDFProcessor()
        text_chunker = TextChunker()
        vector_store = VectorStore()
        
        # Process PDF
        print("Extracting text and metadata...")
        text_content, metadata, page_count = pdf_processor.extract_text_and_metadata(document.file_path)
        print(f"Extracted {len(text_content)} characters from {page_count} pages")
        
        # Chunk text
        print("Chunking text...")
        chunks = text_chunker.chunk_text(text_content, metadata)
        print(f"Created {len(chunks)} chunks")
        
        # Create vector collection
        collection_name = f"kp_yearbook_{document.id}"
        print(f"Creating vector collection: {collection_name}")
        vector_store.create_collection(collection_name, metadata)
        
        # Add chunks to vector store
        print("Adding chunks to vector store...")
        vector_ids = vector_store.add_chunks_to_collection(
            collection_name=collection_name,
            chunks=chunks,
            document_id=str(document.id),
            metadata={"document_title": document.title or document.original_filename}
        )
        print(f"Added {len(vector_ids)} chunks to vector store")
        
        # Update document status
        document.is_processed = True
        document.processing_status = "completed"
        document.chunk_count = len(chunks)
        document.vector_collection_id = collection_name
        db.commit()
        
        print("Document processing completed successfully!")
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_document_processing()
