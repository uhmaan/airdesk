from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables and the .env file.

    Field names map to env vars case-insensitively: database_url <- DATABASE_URL.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://app:app@localhost:5433/airline_support"

    # Azure OpenAI. Optional here so the API and migrations run before Azure is
    # set up; the LLM client checks they are present when it is created.
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    embedding_dimensions: int = 1536
    retrieval_top_k: int = 5
    refusal_min_similarity: float = 0.30

    # Prices in USD per 1 million tokens, for the cost estimate in the request
    # log. Azure list prices, Global deployment (Azure retail price API, Dec 2026).
    chat_input_usd_per_1m: float = 0.40
    chat_output_usd_per_1m: float = 1.60
    embedding_usd_per_1m: float = 0.02

    # Web pages allowed to call the API from a browser (CORS). In .env, a JSON
    # list: CORS_ORIGINS=["https://your-ui.vercel.app"]
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it (also easy to override in tests)."""
    return Settings()
