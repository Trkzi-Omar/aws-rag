"""Embedding and chat backends: Ollama for local work, Amazon Bedrock for production."""

import json
from concurrent.futures import ThreadPoolExecutor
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
    def __init__(self, url: str, model: str, think: bool):
        self.name = f"ollama/{model}"
        self._model = model
        self._think = think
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
                "think": self._think,
                "options": {"temperature": 0},
            },
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


class BedrockEmbedder:
    """Amazon Titan Text Embeddings v2: one text per call, so calls run in parallel."""

    def __init__(self, region: str, model: str):
        import boto3

        self.name = f"bedrock/{model}"
        self._model = model
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def embed(self, texts: list[str]) -> np.ndarray:
        with ThreadPoolExecutor(max_workers=8) as pool:
            return np.asarray(list(pool.map(self._embed_one, texts)), dtype=np.float32)

    def _embed_one(self, text: str) -> list[float]:
        response = self._client.invoke_model(
            modelId=self._model, body=json.dumps({"inputText": text, "normalize": True})
        )
        return json.loads(response["body"].read())["embedding"]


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


def build_embedder(settings: Settings) -> Embedder:
    match settings.provider:
        case "local":
            return OllamaEmbedder(settings.ollama_url, settings.ollama_embed_model)
        case "bedrock":
            return BedrockEmbedder(settings.aws_region, settings.bedrock_embed_model)
    raise _unknown_provider(settings)


def build_chat(settings: Settings) -> ChatModel:
    match settings.provider:
        case "local":
            return OllamaChat(
                settings.ollama_url, settings.ollama_chat_model, settings.ollama_think
            )
        case "bedrock":
            return BedrockChat(settings.aws_region, settings.bedrock_chat_model)
    raise _unknown_provider(settings)


def _unknown_provider(settings: Settings) -> ValueError:
    return ValueError(f"Unknown RAG_PROVIDER {settings.provider!r}: use 'local' or 'bedrock'.")
