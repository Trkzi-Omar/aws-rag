"""Runtime settings, read from environment variables (see .env.example)."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    provider: str
    corpus_dir: Path
    index_dir: Path
    top_k: int
    min_score: float
    ollama_url: str
    ollama_embed_model: str
    ollama_chat_model: str
    ollama_think: bool
    judge_model: str
    aws_region: str
    bedrock_embed_model: str
    bedrock_chat_model: str

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        chat_model = env("OLLAMA_CHAT_MODEL", "gemma4")
        return cls(
            provider=env("RAG_PROVIDER", "local"),
            corpus_dir=Path(env("RAG_CORPUS_DIR", "corpus")),
            index_dir=Path(env("RAG_INDEX_DIR", ".index")),
            top_k=int(env("RAG_TOP_K", "4")),
            min_score=float(env("RAG_MIN_SCORE", "0.45")),
            ollama_url=env("OLLAMA_URL", "http://localhost:11434"),
            ollama_embed_model=env("OLLAMA_EMBED_MODEL", "bge-m3"),
            ollama_chat_model=chat_model,
            ollama_think=env("OLLAMA_THINK", "true").lower() == "true",
            judge_model=env("RAG_JUDGE_MODEL", chat_model),
            aws_region=env("AWS_REGION", "eu-west-1"),
            bedrock_embed_model=env("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0"),
            bedrock_chat_model=env("BEDROCK_CHAT_MODEL", "anthropic.claude-opus-5-5"),
        )
