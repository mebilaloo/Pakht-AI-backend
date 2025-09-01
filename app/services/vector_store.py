"""
Vector store service using ChromaDB for storing and retrieving embeddings
"""

import os
import uuid
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from app.core.config import settings
from app.core.logging import get_logger
from app.services.text_chunker import TextChunk

logger = get_logger(__name__)


class VectorStore:
    """Service for managing vector embeddings using ChromaDB."""
    
    def __init__(self):
        self.logger = logger
        self.client = self._initialize_client()
        self.embedding_function = self._get_embedding_function()
    
    def _initialize_client(self) -> chromadb.Client:
        """Initialize ChromaDB client."""
        try:
            os.makedirs(settings.chroma_persist_directory, exist_ok=True)
            
            client = chromadb.PersistentClient(
                path=settings.chroma_persist_directory,
                settings=Settings(anonymized_telemetry=False, allow_reset=True)
            )
            
            self.logger.info("ChromaDB client initialized", persist_directory=settings.chroma_persist_directory)
            return client
            
        except Exception as e:
            self.logger.error("Failed to initialize ChromaDB client", error=str(e))
            raise
    
    def _get_embedding_function(self):
        """Get the embedding function to use."""
        try:
            if settings.openai_api_key:
                return embedding_functions.OpenAIEmbeddingFunction(
                    api_key=settings.openai_api_key,
                    model_name="text-embedding-3-small"
                )
            else:
                return embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2"
                )
        except Exception as e:
            self.logger.warning("Failed to initialize OpenAI embeddings, using sentence transformers", error=str(e))
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
    
    def create_collection(self, collection_name: str, metadata: Optional[Dict] = None) -> chromadb.Collection:
        """Create a new collection for storing embeddings."""
        try:
            # First try to get existing collection
            try:
                collection = self.client.get_collection(
                    name=collection_name,
                    embedding_function=self.embedding_function
                )
                self.logger.info("Using existing collection", collection_name=collection_name)
                return collection
            except:
                pass
            
            # Create new collection if it doesn't exist
            collection = self.client.create_collection(
                name=collection_name,
                embedding_function=self.embedding_function,
                metadata=metadata or {}
            )
            
            self.logger.info("Created new collection", collection_name=collection_name)
            return collection
            
        except Exception as e:
            self.logger.error("Failed to create collection", collection_name=collection_name, error=str(e))
            raise
    
    def get_collection(self, collection_name: str) -> chromadb.Collection:
        """Get an existing collection."""
        try:
            collection = self.client.get_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            return collection
            
        except Exception as e:
            self.logger.error("Failed to get collection", collection_name=collection_name, error=str(e))
            raise
    
    def add_chunks_to_collection(
        self,
        collection_name: str,
        chunks: List[TextChunk],
        document_id: str,
        metadata: Optional[Dict] = None
    ) -> List[str]:
        """Add text chunks to a collection with embeddings."""
        try:
            collection = self.get_collection(collection_name)
            
            ids = []
            texts = []
            metadatas = []
            
            for chunk in chunks:
                chunk_id = str(uuid.uuid4())
                ids.append(chunk_id)
                texts.append(chunk.content)
                
                # Build metadata, filtering out None values
                chunk_metadata = {
                    "document_id": document_id,
                    "chunk_index": chunk.chunk_index,
                    "word_count": chunk.word_count,
                    "char_count": chunk.char_count,
                }
                
                # Add page_number only if it's not None
                if chunk.page_number is not None:
                    chunk_metadata["page_number"] = chunk.page_number
                
                # Add chunk metadata, filtering out None values
                if chunk.metadata:
                    for key, value in chunk.metadata.items():
                        if value is not None:
                            chunk_metadata[key] = value
                
                # Add additional metadata, filtering out None values
                if metadata:
                    for key, value in metadata.items():
                        if value is not None:
                            chunk_metadata[key] = value
                metadatas.append(chunk_metadata)
            
            collection.add(ids=ids, documents=texts, metadatas=metadatas)
            
            self.logger.info(
                "Added chunks to collection",
                collection_name=collection_name,
                document_id=document_id,
                chunk_count=len(chunks)
            )
            
            return ids
            
        except Exception as e:
            self.logger.error(
                "Failed to add chunks to collection",
                collection_name=collection_name,
                document_id=document_id,
                error=str(e)
            )
            raise
    
    def search_similar(
        self,
        collection_name: str,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar documents in a collection."""
        try:
            collection = self.get_collection(collection_name)
            
            results = collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filter_metadata
            )
            
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if results['distances'] else None,
                        'id': results['ids'][0][i] if results['ids'] else None
                    })
            
            self.logger.info(
                "Search completed",
                collection_name=collection_name,
                query_length=len(query),
                results_count=len(formatted_results)
            )
            
            return formatted_results
            
        except Exception as e:
            self.logger.error(
                "Search failed",
                collection_name=collection_name,
                query=query,
                error=str(e)
            )
            raise
