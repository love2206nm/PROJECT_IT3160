"""
Infrastructure Configuration Module.
Loads environment variables and application settings using pydantic-settings.
"""

from pathlib import Path
from typing import Optional, List, Union
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralized configuration management for AI Career Copilot.
    Validates environment variables and provides sensible defaults.
    """
    # Application Info
    APP_NAME: str = "AI Career Copilot"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_V1_STR: str = "/api/v1"
    CORS_ORIGINS: List[str] = Field(default_factory=lambda: ["*"])

    # Project Directories (Defaults to absolute workspace paths)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_RAW_DIR: Path = Field(default_factory=lambda: Path("data/raw_data"))
    DATA_CLEAN_DIR: Path = Field(default_factory=lambda: Path("data/clean_data"))
    MODEL_DIR: Path = Field(default_factory=lambda: Path("models"))
    FAISS_INDEX_DIR: Path = Field(default_factory=lambda: Path("models/faiss_index"))
    RAG_EMBEDDER_DIR: Path = Field(default_factory=lambda: Path("models/embedder"))
    STATIC_DIR: Path = Field(default_factory=lambda: Path("frontend"))

    # LLM Providers & API Keys
    DEEPSEEK_API_KEY: Optional[str] = None
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_API_KEYS: Optional[Union[List[str], str]] = None
    GEMINI_FALLBACK_MODELS: List[str] = Field(
        default_factory=lambda: [
            "gemini-flash-lite-latest",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
        ]
    )
    OPENAI_API_KEY: Optional[str] = None

    FAST_LLM_PROVIDER: str = "gemini"  # "gemini" | "deepseek" | "openai"
    FAST_LLM_MODEL: str = "gemini-flash-lite-latest"
    REASONING_LLM_MODEL: str = "gemini-flash-lite-latest"

    # Hybrid Router & ML Algorithm Parameters
    ROUTER_CONFIDENCE_THRESHOLD: float = 0.90
    CLUSTERING_N_CLUSTERS: int = 23
    CORRELATION_THRESHOLD: float = 0.85
    CROSS_GROUP_THRESHOLD: float = 0.95

    # XGBoost Risk Predictor Hyperparameters
    XGB_MAX_DEPTH: int = 3
    XGB_LEARNING_RATE: float = 0.05
    XGB_N_ESTIMATORS: int = 100
    XGB_SUBSAMPLE: float = 0.8
    XGB_COLSAMPLE_BYTREE: float = 0.8
    XGB_REG_ALPHA: float = 1.0
    XGB_REG_LAMBDA: float = 2.0

    # Transition Utility Weights
    WEIGHT_SIMILARITY: float = 0.50
    WEIGHT_AI_SAFETY: float = 0.35
    WEIGHT_SALARY: float = 0.15
    SAFETY_MARGIN_DELTA: float = 10.0

    # RAG & Copilot Parameters
    RAG_TOP_K: int = 5
    RAG_EMBEDDING_PROVIDER: str = "local_onnx"  # "local_onnx" | "gemini"
    RAG_EMBEDDING_MODEL: str = "Xenova/all-MiniLM-L6-v2"
    RAG_EMBEDDING_DIM: int = 384
    RAG_RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RAG_USE_RERANKER: bool = False
    MAX_CRITIC_ITERATIONS: int = 2

    @property
    def all_gemini_keys(self) -> List[str]:
        """Resolves list of configured Gemini API keys from single or multi-key env."""
        keys: List[str] = []
        if isinstance(self.GEMINI_API_KEYS, str):
            for k in self.GEMINI_API_KEYS.split(","):
                k_clean = k.strip()
                if k_clean and k_clean not in keys:
                    keys.append(k_clean)
        elif isinstance(self.GEMINI_API_KEYS, list):
            for k in self.GEMINI_API_KEYS:
                k_clean = str(k).strip()
                if k_clean and k_clean not in keys:
                    keys.append(k_clean)

        # Only fallback to GEMINI_API_KEY if no keys were provided in GEMINI_API_KEYS
        if not keys and self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip():
            keys.append(self.GEMINI_API_KEY.strip())

        return keys

    # Logging Parameters
    LOG_LEVEL: str = "INFO"
    LOG_DIR: Path = Field(default_factory=lambda: Path("logs"))
    LOG_FILE: str = "job_advisor.log"
    LOG_TO_CONSOLE: bool = True
    LOG_TO_FILE: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
