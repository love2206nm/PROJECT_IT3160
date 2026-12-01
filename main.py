"""
Application Server Runner.
Entrypoint to start the AI Career Copilot FastAPI server locally or in production (Render / Docker).
"""

import os
import uvicorn

from source.infrastructure.config import settings
from source.infrastructure.logger import get_logger
from source.api.app import app  # Export app for ASGI servers like gunicorn/uvicorn

logger = get_logger(__name__)

if __name__ == "__main__":
    # Support dynamic PORT environment variable (standard in Render, Cloud Run, HF Spaces, Railway)
    port = int(os.getenv("PORT", settings.API_PORT))
    host = os.getenv("HOST", settings.API_HOST)

    logger.info("Starting %s on http://%s:%s (env=%s)", settings.APP_NAME, host, port, settings.APP_ENV)
    logger.info("Interactive Swagger API Docs: http://%s:%s/docs", host, port)

    run_kwargs = {
        "host": host,
        "port": port,
        "log_level": settings.LOG_LEVEL.lower(),
        "workers": 1,
    }
    if settings.DEBUG:
        run_kwargs.update({
            "reload": True,
            "reload_dirs": ["source", "frontend"],
            "reload_includes": ["*.py", "*.html", "*.css", "*.js"],
            "reload_excludes": [".git/*", "models/*", "data/*", "logs/*", "*.log"],
        })

    uvicorn.run("source.api.app:app", **run_kwargs)
