"""Embedding and chat backends: Ollama for local work, Amazon Bedrock for production."""

import json
from typing import Protocol

import httpx
import numpy as np

from rag.config import Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class ChatModel(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


class OllamaEmbedder:
    def __init__(self, url: str, model: str):
        self.name = f"ollama/{model}"
        self._model = model
        self._http = httpx.Client(base_url=url, timeout=120)

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self._http.post("/api/embed", json={"model": self._model, "input": texts})
        response.raise_for_status()
        return np.asarray(response.json()["embeddings"], dtype=np.float32)


class OllamaChat:
    def __init__(self, url: str, model: str):
        self.name = f"ollama/{model}"
        self._model = model
        self._http = httpx.Client(base_url=url, timeout=300)

    def generate(self, system: str, prompt: str) -> str:
        response = self._http.post(
            "/api/chat",
            json={
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


class BedrockEmbedder:
    """Amazon Titan Text Embeddings v2, one text per call (the model has no batch input)."""

    def __init__(self, region: str, model: str):
        import boto3

        self.name = f"bedrock/{model}"
        self._model = model
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            response = self._client.invoke_model(
                modelId=self._model, body=json.dumps({"inputText": text, "normalize": True})
            )
            vectors.append(json.loads(response["body"].read())["embedding"])
        return np.asarray(vectors, dtype=np.float32)


class BedrockChat:
    """Claude on Amazon Bedrock, through the Anthropic SDK's Bedrock client."""

    def __init__(self, region: str, model: str):
        from anthropic import AnthropicBedrockMantle

        self.name = f"bedrock/{model}"
        self._model = model
        self._client = AnthropicBedrockMantle(aws_region=region)

    def generate(self, system: str, prompt: str) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low"},
        )
        if message.stop_reason == "refusal":
            raise RuntimeError("The model declined to answer this request.")
        return "".join(block.text for block in message.content if block.type == "text").strip()


def build_providers(settings: Settings) -> tuple[Embedder, ChatModel]:
    if settings.provider == "local":
        return (
            OllamaEmbedder(settings.ollama_url, settings.ollama_embed_model),
            OllamaChat(settings.ollama_url, settings.ollama_chat_model),
        )
    if settings.provider == "bedrock":
        return (
            BedrockEmbedder(settings.aws_region, settings.bedrock_embed_model),
            BedrockChat(settings.aws_region, settings.bedrock_chat_model),
        )
    raise ValueError(f"Unknown RAG_PROVIDER {settings.provider!r}: use 'local' or 'bedrock'.")
