#!/usr/bin/env python3
"""
Main entry point for PakhtAI YearbooX Backend
"""

import uvicorn
from app.core.config import settings
from app.core.logging import logger

if __name__ == "__main__":
    logger.info("Starting PakhtAI YearbooX Backend")
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=True
    )
