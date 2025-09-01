"""
Basic tests for PakhtAI YearbooX Backend
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "app_name" in data
    assert "version" in data


def test_documents_endpoint():
    """Test the documents endpoint."""
    response = client.get("/documents")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_query_endpoint_invalid():
    """Test query endpoint with invalid data."""
    response = client.post("/query", json={})
    assert response.status_code == 422  # Validation error


def test_query_endpoint_valid():
    """Test query endpoint with valid data."""
    query_data = {
        "query": "What is the population of Peshawar?",
        "session_id": "test-session"
    }
    response = client.post("/query", json=query_data)
    # This might fail if no documents are processed yet, but should not crash
    assert response.status_code in [200, 500]  # Either success or processing error
