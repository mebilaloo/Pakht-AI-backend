"""
Main FastAPI application for PakhtAI YearbooX Backend
"""

import os
import uuid
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func
from pydantic import BaseModel

from app.core.config import settings
from app.core.database import get_db, init_db
from app.core.logging import get_logger
from app.models.document import Document, DocumentChunk
from app.models.query import Query, QuerySource
from app.services.pdf_processor import PDFProcessor
from app.services.text_chunker import TextChunker
from app.services.vector_store import VectorStore
from app.services.langgraph_rag import LangGraphRAG

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production-level LangGraph and RAG backend for PakhtAI YearbooX module"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=settings.allowed_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
pdf_processor = PDFProcessor()
text_chunker = TextChunker()
vector_store = VectorStore()
rag_system = LangGraphRAG()


# Pydantic models for API requests/responses
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    filters: Optional[dict] = None


class QueryResponse(BaseModel):
    query_id: int
    query: str
    response: Optional[str] = None
    sources: List[dict] = []
    processing_time: Optional[int] = None
    success: bool
    error: Optional[str] = None

    class Config:
        from_attributes = True


class DocumentResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_size: int
    is_processed: bool
    processing_status: str
    num_pages: Optional[int] = None
    chunk_count: int
    created_at: datetime

    class Config:
        from_attributes = True


class UploadResponse(BaseModel):
    document_id: int
    filename: str
    message: str
    processing_status: str

    class Config:
        from_attributes = True


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "timestamp": datetime.utcnow().isoformat()
    }


# Document upload endpoint
@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Upload and process a PDF document."""
    try:
        # Validate file
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        if file.size > settings.max_file_size:
            raise HTTPException(status_code=400, detail="File size exceeds maximum limit")
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        filename = f"{file_id}.pdf"
        file_path = os.path.join(settings.upload_dir, filename)
        
        # Ensure upload directory exists
        os.makedirs(settings.upload_dir, exist_ok=True)
        
        # Save file
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Create document record
        document = Document(
            filename=filename,
            original_filename=file.filename,
            file_path=file_path,
            file_size=file.size,
            mime_type=file.content_type,
            processing_status="pending"
        )
        
        db.add(document)
        db.commit()
        db.refresh(document)
        
        # Start background processing
        background_tasks.add_task(process_document_background, document.id, file_path, db)
        
        logger.info("Document uploaded successfully", document_id=document.id, filename=file.filename)
        
        return UploadResponse(
            document_id=document.id,
            filename=file.filename,
            message="Document uploaded successfully. Processing started in background.",
            processing_status="pending"
        )
        
    except Exception as e:
        logger.error("Document upload failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


# Document processing background task
async def process_document_background(document_id: int, file_path: str, db: Session):
    """Background task to process uploaded documents."""
    try:
        logger.info("Starting background document processing", document_id=document_id)
        
        # Update status to processing
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            logger.error("Document not found for processing", document_id=document_id)
            return
        
        document.processing_status = "processing"
        db.commit()
        
        # Process PDF
        text_content, metadata, page_count = pdf_processor.extract_text_and_metadata(file_path)
        
        # Update document metadata
        document.title = metadata.get("title")
        document.author = metadata.get("author")
        document.subject = metadata.get("subject")
        document.num_pages = page_count
        document.metadata = metadata
        
        # Chunk text
        chunks = text_chunker.chunk_text(text_content, metadata)
        
        # Create vector collection
        collection_name = f"kp_yearbook_{document_id}"
        vector_store.create_collection(collection_name, metadata)
        
        # Add chunks to vector store (skip if already exists)
        try:
            vector_ids = vector_store.add_chunks_to_collection(
                collection_name=collection_name,
                chunks=chunks,
                document_id=str(document_id),
                metadata={"document_title": document.title or document.original_filename}
            )
        except Exception as e:
            self.logger.warning("Chunks may already exist in vector store", error=str(e))
            # Generate dummy IDs for existing chunks
            vector_ids = [f"chunk_{i}" for i in range(len(chunks))]
        
        # Save chunks to database
        for i, chunk in enumerate(chunks):
            db_chunk = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                vector_id=vector_ids[i] if i < len(vector_ids) else None,
                embedding_model="openai" if settings.openai_api_key else "sentence-transformers",
                metadata=chunk.metadata
            )
            db.add(db_chunk)
        
        # Update document status
        document.is_processed = True
        document.processing_status = "completed"
        document.chunk_count = len(chunks)
        document.vector_collection_id = collection_name
        document.processed_at = datetime.utcnow()
        
        db.commit()
        
        logger.info(
            "Document processing completed",
            document_id=document_id,
            chunk_count=len(chunks),
            collection_name=collection_name
        )
        
    except Exception as e:
        logger.error("Background document processing failed", document_id=document_id, error=str(e))
        
        # Update document status to failed
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            document.processing_status = "failed"
            document.processing_error = str(e)
            db.commit()


# Query endpoint
@app.post("/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """Process a query using the RAG system with caching."""
    try:
        start_time = datetime.utcnow()
        
        # Check for existing cached query (case-insensitive, trimmed)
        normalized_query = request.query.strip().lower()
        existing_query = db.query(Query).filter(
            Query.user_query.ilike(normalized_query),
            Query.status == "completed"
        ).order_by(Query.created_at.desc()).first()
        
        if existing_query:
            # Return cached result
            logger.info("Returning cached query result", query_id=existing_query.id, original_query=request.query)
            
            # Get cached sources
            cached_sources = []
            for source in existing_query.sources:
                cached_sources.append({
                    "content": source.source_content,
                    "metadata": {"document_title": source.source_name},
                    "relevance_score": source.relevance_score / 100.0 if source.relevance_score else 0
                })
            
            return QueryResponse(
                query_id=existing_query.id,
                query=request.query,
                response=existing_query.ai_response,
                sources=cached_sources,
                processing_time=existing_query.processing_time,
                success=True,
                error=None
            )
        
        # Create new query record
        query_record = Query(
            session_id=request.session_id or str(uuid.uuid4()),
            user_query=request.query,
            query_type="general",
            filters=request.filters,
            status="processing"
        )
        
        db.add(query_record)
        db.commit()
        db.refresh(query_record)
        
        # Process query with RAG system
        rag_response = await rag_system.process_query(request.query)
        
        # Calculate processing time
        processing_time = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        
        # Update query record
        query_record.ai_response = rag_response.get("response")
        query_record.processing_time = processing_time
        query_record.model_used = "claude-3-sonnet" if settings.anthropic_api_key else "gpt-4"
        query_record.status = "completed" if rag_response.get("success") else "failed"
        query_record.error_message = rag_response.get("error")
        query_record.completed_at = datetime.utcnow()
        
        # Save sources
        if rag_response.get("sources"):
            for source in rag_response["sources"]:
                query_source = QuerySource(
                    query_id=query_record.id,
                    source_type="document",
                    source_name=source.get("metadata", {}).get("document_title", "Unknown"),
                    source_content=source.get("content", ""),
                    relevance_score=int(source.get("relevance_score", 0) * 100)
                )
                db.add(query_source)
        
        db.commit()
        
        logger.info(
            "Query processed successfully",
            query_id=query_record.id,
            processing_time=processing_time,
            success=rag_response.get("success")
        )
        
        return QueryResponse(
            query_id=query_record.id,
            query=request.query,
            response=rag_response.get("response", ""),
            sources=rag_response.get("sources", []),
            processing_time=processing_time,
            success=rag_response.get("success", False),
            error=rag_response.get("error")
        )
        
    except Exception as e:
        logger.error("Query processing failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


# Get documents endpoint
@app.get("/documents", response_model=List[DocumentResponse])
async def get_documents(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Get list of uploaded documents."""
    try:
        documents = db.query(Document).offset(skip).limit(limit).all()
        return [DocumentResponse.from_orm(doc) for doc in documents]
        
    except Exception as e:
        logger.error("Failed to get documents", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get documents: {str(e)}")


# Get document details endpoint
@app.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: int, db: Session = Depends(get_db)):
    """Get details of a specific document."""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return DocumentResponse.from_orm(document)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get document", document_id=document_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get document: {str(e)}")


# Get query history endpoint
@app.get("/queries", response_model=List[QueryResponse])
async def get_query_history(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get query history with caching information."""
    try:
        queries = db.query(Query).order_by(Query.created_at.desc()).offset(skip).limit(limit).all()
        
        query_responses = []
        for query in queries:
            # Get sources for each query
            sources = []
            for source in query.sources:
                sources.append({
                    "content": source.source_content,
                    "metadata": {"document_title": source.source_name},
                    "relevance_score": source.relevance_score / 100.0 if source.relevance_score else 0
                })
            
            query_responses.append(QueryResponse(
                query_id=query.id,
                query=query.user_query,
                response=query.ai_response,
                sources=sources,
                processing_time=query.processing_time,
                success=query.status == "completed",
                error=query.error_message
            ))
        
        return query_responses
        
    except Exception as e:
        logger.error("Failed to get query history", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get query history: {str(e)}")


# Get cache statistics endpoint
@app.get("/cache/stats")
async def get_cache_stats(db: Session = Depends(get_db)):
    """Get query cache statistics."""
    try:
        total_queries = db.query(Query).count()
        completed_queries = db.query(Query).filter(Query.status == "completed").count()
        unique_queries = db.query(Query.user_query).distinct().count()
        
        # Calculate cache hit rate (queries that were duplicates)
        duplicate_queries = total_queries - unique_queries
        cache_hit_rate = (duplicate_queries / total_queries * 100) if total_queries > 0 else 0
        
        return {
            "total_queries": total_queries,
            "completed_queries": completed_queries,
            "unique_queries": unique_queries,
            "duplicate_queries": duplicate_queries,
            "cache_hit_rate_percentage": round(cache_hit_rate, 2),
            "average_processing_time_ms": db.query(func.avg(Query.processing_time)).filter(Query.processing_time.isnot(None)).scalar() or 0
        }
        
    except Exception as e:
        logger.error("Failed to get cache stats", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get cache stats: {str(e)}")


# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    """Initialize application on startup."""
    try:
        init_db()
        logger.info("Application started successfully")
    except Exception as e:
        logger.error("Failed to initialize application", error=str(e))
        raise
