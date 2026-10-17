"""
Application Server Runner.
Entrypoint to start the AI Career Copilot FastAPI server locally or in production.
"""

import os
import sys
import uvicorn

# Configure UTF-8 output encoding across Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from source.infrastructure.config import settings
from source.infrastructure.logger import get_logger
from source.api.app import app  # Export app for ASGI servers like gunicorn/uvicorn

logger = get_logger(__name__)

if __name__ == "__main__":
    # Support dynamic PORT environment variable (standard in Hugging Face, Render, Railway, Heroku)
    port = int(os.getenv("PORT", settings.API_PORT))
    host = os.getenv("HOST", settings.API_HOST)

    logger.info("Starting %s on http://%s:%s", settings.APP_NAME, host, port)
    logger.info("Interactive Swagger API Docs: http://%s:%s/docs", host, port)

    # Disable auto-reload for rock-solid stability during file uploads
    uvicorn.run(
        "source.api.app:app",
        host=host,
        port=port,
        reload=False,
        log_level=settings.LOG_LEVEL.lower(),
    )
