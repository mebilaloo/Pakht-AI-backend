"""
Query models for storing user queries and AI responses
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import Column, Integer, String, DateTime, Text, Boolean, JSON, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.core.database import Base


class Query(Base):
    """Model for storing user queries and their responses."""
    
    __tablename__ = "queries"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(255), nullable=False, index=True)
    user_query = Column(Text, nullable=False)
    ai_response = Column(Text, nullable=True)
    
    # Query metadata
    query_type = Column(String(50), default="general", nullable=False)  # general, kpi, comparison, etc.
    filters = Column(JSON, nullable=True)  # Applied filters
    context = Column(JSON, nullable=True)  # Additional context
    
    # Processing information
    processing_time = Column(Integer, nullable=True)  # in milliseconds
    tokens_used = Column(Integer, nullable=True)
    model_used = Column(String(100), nullable=True)
    
    # Status
    status = Column(String(50), default="pending", nullable=False)  # pending, processing, completed, failed
    error_message = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    sources = relationship("QuerySource", back_populates="query")
    
    def __repr__(self) -> str:
        return f"<Query(id={self.id}, session_id='{self.session_id}', status='{self.status}')>"


class QuerySource(Base):
    """Model for storing sources used in query responses."""
    
    __tablename__ = "query_sources"
    
    id = Column(Integer, primary_key=True, index=True)
    query_id = Column(Integer, ForeignKey("queries.id"), nullable=False)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=True)
    chunk_id = Column(Integer, ForeignKey("document_chunks.id"), nullable=True)
    
    # Source information
    source_type = Column(String(50), nullable=False)  # document, chunk, external
    source_name = Column(String(255), nullable=False)
    source_content = Column(Text, nullable=True)
    relevance_score = Column(Integer, nullable=True)  # 0-100
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    # Relationships
    query = relationship("Query", back_populates="sources")
    
    def __repr__(self) -> str:
        return f"<QuerySource(id={self.id}, query_id={self.query_id}, source_type='{self.source_type}')>"
