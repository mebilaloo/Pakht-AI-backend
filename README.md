# PakhtAI YearbooX Backend

A production-level LangGraph and RAG backend for the PakhtAI YearbooX module, designed to process KP (Khyber Pakhtunkhwa) yearbook documents and provide intelligent querying capabilities.

## Features

- **PDF Processing**: Extract text and metadata from PDF documents
- **Text Chunking**: Intelligent text segmentation for RAG
- **Vector Storage**: ChromaDB-based vector embeddings
- **LangGraph Workflow**: Sophisticated RAG pipeline with state management
- **FastAPI Backend**: RESTful API with async processing
- **Database Integration**: PostgreSQL with SQLAlchemy ORM
- **Background Processing**: Async document processing
- **Structured Logging**: Comprehensive logging with structlog

## Tech Stack

- **Python 3.11+**
- **FastAPI** - Web framework
- **LangGraph** - AI workflow orchestration
- **LangChain** - LLM integration
- **ChromaDB** - Vector database
- **PostgreSQL** - Primary database
- **SQLAlchemy** - ORM
- **PyMuPDF/pdfplumber** - PDF processing
- **OpenAI/Anthropic** - LLM providers

## Quick Start

### 1. Environment Setup

```bash
# Clone the repository
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy environment template
cp env.example .env

# Edit .env with your configuration
# Required: DATABASE_URL, SECRET_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### 3. Database Setup

```bash
# Install PostgreSQL and create database
createdb pakhtai_yearbox

# The application will auto-create tables on startup
```

### 4. Run the Application

```bash
# Development mode
python run.py

# Or with uvicorn directly
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health Check
```http
GET /health
```

### Document Upload
```http
POST /documents/upload
Content-Type: multipart/form-data

file: [PDF file]
```

### Query Processing
```http
POST /query
Content-Type: application/json

{
  "query": "What is the literacy rate in Swat district?",
  "session_id": "optional-session-id",
  "filters": {
    "year": "2024",
    "district": "swat"
  }
}
```

### Get Documents
```http
GET /documents?skip=0&limit=10
```

### Get Document Details
```http
GET /documents/{document_id}
```

## Architecture

### Core Components

1. **PDF Processor** (`app/services/pdf_processor.py`)
   - Extracts text and metadata from PDFs
   - Uses PyMuPDF and pdfplumber for robust extraction

2. **Text Chunker** (`app/services/text_chunker.py`)
   - Splits documents into manageable chunks
   - Maintains semantic boundaries and overlap

3. **Vector Store** (`app/services/vector_store.py`)
   - Manages ChromaDB collections
   - Handles embeddings and similarity search

4. **LangGraph RAG** (`app/services/langgraph_rag.py`)
   - Orchestrates the RAG workflow
   - Manages state and processing steps

### Data Flow

1. **Document Upload**: PDF → Text Extraction → Chunking → Vector Embeddings → Storage
2. **Query Processing**: Query → Vector Search → Context Retrieval → LLM Generation → Response

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | Required |
| `OPENAI_API_KEY` | OpenAI API key | Optional |
| `ANTHROPIC_API_KEY` | Anthropic API key | Optional |
| `CHROMA_PERSIST_DIRECTORY` | ChromaDB storage path | `./data/chroma` |
| `UPLOAD_DIR` | File upload directory | `./uploads` |
| `MAX_FILE_SIZE` | Maximum file size (bytes) | `10485760` (10MB) |
| `LOG_LEVEL` | Logging level | `INFO` |

### Database Schema

- **documents**: PDF metadata and processing status
- **document_chunks**: Text chunks with vector information
- **queries**: User queries and AI responses
- **query_sources**: Sources used in responses

## Development

### Code Quality

```bash
# Format code
black app/
isort app/

# Type checking
mypy app/

# Linting
flake8 app/
```

### Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=app
```

### Database Migrations

```bash
# Create migration
alembic revision --autogenerate -m "Description"

# Apply migrations
alembic upgrade head
```

## Production Deployment

### Docker Setup

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Considerations

1. **Database**: Use managed PostgreSQL service
2. **Vector Store**: Consider ChromaDB cloud or self-hosted
3. **File Storage**: Use cloud storage (S3, GCS) for uploads
4. **Caching**: Implement Redis for session management
5. **Monitoring**: Add Prometheus metrics and health checks

## Troubleshooting

### Common Issues

1. **PDF Processing Fails**
   - Check file format and size
   - Verify PyMuPDF installation
   - Check file permissions

2. **Vector Store Errors**
   - Ensure ChromaDB directory is writable
   - Check embedding model availability
   - Verify API keys for OpenAI/Anthropic

3. **Database Connection Issues**
   - Verify DATABASE_URL format
   - Check PostgreSQL service status
   - Ensure database exists

### Logs

Application logs are structured and include:
- Request/response details
- Processing steps and timing
- Error context and stack traces
- Performance metrics

## Contributing

1. Follow the existing code style (Black, isort)
2. Add type hints to all functions
3. Include comprehensive docstrings
4. Write tests for new features
5. Update documentation

## License

This project is part of the PakhtAI initiative for Khyber Pakhtunkhwa data analysis.
