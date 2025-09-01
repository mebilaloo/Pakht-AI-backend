"""
LangGraph RAG workflow for intelligent query processing
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain.schema import HumanMessage, SystemMessage
from app.core.config import settings
from app.core.logging import get_logger
from app.services.vector_store import VectorStore

logger = get_logger(__name__)


@dataclass
class RAGState:
    """State for the RAG workflow."""
    query: str
    context: Optional[List[Dict]] = None
    response: Optional[str] = None
    sources: Optional[List[Dict]] = None
    error: Optional[str] = None
    processing_steps: List[str] = None
    
    def __post_init__(self):
        if self.processing_steps is None:
            self.processing_steps = []


class LangGraphRAG:
    """LangGraph-based RAG system for intelligent query processing."""
    
    def __init__(self):
        self.logger = logger
        self.vector_store = VectorStore()
        self.llm = self._initialize_llm()
        self.workflow = self._create_workflow()
    
    def _initialize_llm(self):
        """Initialize the language model."""
        try:
            # Try OpenAI first if available
            if settings.openai_api_key and settings.openai_api_key != "dummy":
                return ChatOpenAI(
                    model="gpt-4-turbo-preview",
                    api_key=settings.openai_api_key,
                    temperature=0.1
                )
            # Try Anthropic if OpenAI is not available
            elif settings.anthropic_api_key and settings.anthropic_api_key != "your_anthropic_api_key_here":
                return ChatAnthropic(
                    model="claude-3-sonnet-20240229",
                    api_key=settings.anthropic_api_key,
                    temperature=0.1
                )
            else:
                raise ValueError("No valid AI model API key configured")
                
        except Exception as e:
            self.logger.error("Failed to initialize language model", error=str(e))
            raise
    
    def _create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow."""
        
        # Create the state graph with dictionary state
        workflow = StateGraph(dict)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("generate", self._generate_response)
        workflow.add_node("format_response", self._format_response)
        
        # Define the flow
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "format_response")
        workflow.add_edge("format_response", END)
        
        # Compile the workflow
        return workflow.compile()
    
    def _retrieve_context(self, state: Dict) -> Dict:
        """Retrieve relevant context from the vector store."""
        try:
            state["processing_steps"].append("retrieve_context")
            self.logger.info("Retrieving context for query", query=state["query"])
            
            # Search for relevant documents
            search_results = self.vector_store.search_similar(
                collection_name="kp_yearbook_1",  # Use the actual collection name
                query=state["query"],
                n_results=5
            )
            
            state["context"] = search_results
            self.logger.info("Retrieved context", context_count=len(search_results))
            
            return state
            
        except Exception as e:
            self.logger.error("Failed to retrieve context", error=str(e))
            state["error"] = f"Failed to retrieve context: {str(e)}"
            return state
    
    def _generate_response(self, state: Dict) -> Dict:
        """Generate response using the retrieved context."""
        try:
            state["processing_steps"].append("generate_response")
            self.logger.info("Generating response")
            
            if not state["context"]:
                state["error"] = "No context available for response generation"
                return state
            
            # Prepare context for the LLM
            context_text = self._prepare_context(state["context"])
            
            # Create system prompt
            system_prompt = self._create_system_prompt()
            
            # Create user message
            user_message = f"""
            Query: {state['query']}
            
            Context from KP Yearbook documents:
            {context_text}
            
            Please provide a comprehensive and accurate response based on the context provided. 
            If the context doesn't contain enough information to answer the query, please say so.
            Focus on KP-specific data and insights.
            """
            
            # Generate response
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ]
            
            response = self.llm.invoke(messages)
            state["response"] = response.content
            
            self.logger.info("Generated response", response_length=len(state["response"]))
            
            return state
            
        except Exception as e:
            self.logger.error("Failed to generate response", error=str(e))
            state["error"] = f"Failed to generate response: {str(e)}"
            return state
    
    def _format_response(self, state: Dict) -> Dict:
        """Format the final response with sources."""
        try:
            state["processing_steps"].append("format_response")
            
            if state["context"]:
                state["sources"] = [
                    {
                        "content": result["document"][:200] + "..." if len(result["document"]) > 200 else result["document"],
                        "metadata": result["metadata"],
                        "relevance_score": 1 - (result["distance"] or 0)
                    }
                    for result in state["context"]
                ]
            
            self.logger.info("Formatted response", sources_count=len(state["sources"] or []))
            
            return state
            
        except Exception as e:
            self.logger.error("Failed to format response", error=str(e))
            state["error"] = f"Failed to format response: {str(e)}"
            return state
    
    def _prepare_context(self, context: List[Dict]) -> str:
        """Prepare context for the LLM."""
        context_parts = []
        
        for i, result in enumerate(context, 1):
            content = result["document"]
            metadata = result["metadata"]
            
            # Add page information if available
            page_info = ""
            if metadata.get("page_number"):
                page_info = f" (Page {metadata['page_number']})"
            
            context_parts.append(f"Source {i}{page_info}:\n{content}\n")
        
        return "\n".join(context_parts)
    
    def _create_system_prompt(self) -> str:
        """Create the system prompt for the LLM."""
        return """
        You are PakhtAI, an intelligent assistant specialized in analyzing Khyber Pakhtunkhwa (KP) data and documents.
        
        Your role is to:
        1. Provide accurate, data-driven responses based on KP yearbook documents
        2. Focus on KP-specific insights, statistics, and trends
        3. Be precise with numbers, dates, and factual information
        4. Acknowledge when information is not available in the provided context
        5. Structure responses clearly with relevant sections when appropriate
        
        Key areas of expertise:
        - Demographics and population data
        - Economic indicators and development metrics
        - Education statistics and literacy rates
        - Healthcare access and infrastructure
        - Governance and administrative data
        - Regional comparisons within KP
        
        Always maintain a professional, analytical tone and prioritize accuracy over speculation.
        """
    
    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process a query through the RAG workflow."""
        try:
            self.logger.info("Starting RAG query processing", query=query)
            
            # Initialize state as dictionary
            initial_state = {
                "query": query,
                "context": None,
                "response": None,
                "sources": None,
                "error": None,
                "processing_steps": []
            }
            
            # Run the workflow
            final_state = await self.workflow.ainvoke(initial_state)
            
            # Prepare response
            response = {
                "query": final_state.get("query"),
                "response": final_state.get("response"),
                "sources": final_state.get("sources", []),
                "error": final_state.get("error"),
                "processing_steps": final_state.get("processing_steps", []),
                "success": final_state.get("error") is None
            }
            
            self.logger.info(
                "RAG query processing completed",
                success=response["success"],
                processing_steps=len(final_state.get("processing_steps", []))
            )
            
            return response
            
        except Exception as e:
            self.logger.error("RAG query processing failed", error=str(e))
            return {
                "query": query,
                "response": None,
                "sources": [],
                "error": f"Processing failed: {str(e)}",
                "processing_steps": [],
                "success": False
            }
