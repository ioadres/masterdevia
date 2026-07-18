from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    COHERE_API_URL: str = ""
    COHERE_API_KEY: str
    QDRANT_API_KEY: str = ""
    QDRANT_URL: str = "http://localhost:6333"
    SSL_VERIFY: bool = False


settings = Settings()

