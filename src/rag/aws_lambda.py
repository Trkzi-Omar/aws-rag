"""AWS Lambda entry point behind API Gateway: POST {"question": "..."} returns the answer as JSON.

The index built by `rag ingest` is published to S3 (RAG_INDEX_BUCKET) and copied to /tmp
once per container, so warm invocations only pay for the question. Each answer logs one
JSON line that CloudWatch metric filters turn into question and refusal counts.
"""

import base64
import json
import os
import time
from functools import cache

from rag.config import Settings
from rag.index import INDEX_FILES, VectorIndex
from rag.pipeline import RagPipeline
from rag.providers import build_chat, build_embedder


def handler(event: dict, context: object) -> dict:
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode()
    try:
        question = json.loads(body)["question"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return _response(400, {"error": 'expected a JSON body {"question": "..."}'})

    pipeline = _pipeline()  # cold start (S3 download, index load) stays out of the latency
    started = time.perf_counter()
    answer = pipeline.ask(question)
    latency_ms = round((time.perf_counter() - started) * 1000)
    # Never log the question itself: customers type personal data into chat boxes.
    log = {"event": "answer", "refused": int(not answer.grounded), "latency_ms": latency_ms}
    print(json.dumps(log))

    sources = [{"title": c.title, "score": round(s, 2)} for c, s in answer.sources]
    return _response(200, {"answer": answer.text, "grounded": answer.grounded, "sources": sources})


@cache
def _pipeline() -> RagPipeline:
    import boto3  # only in the `bedrock` extra, like the Bedrock providers

    settings = Settings.from_env()
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3")
    for name in INDEX_FILES:
        s3.download_file(os.environ["RAG_INDEX_BUCKET"], name, str(settings.index_dir / name))
    embedder = build_embedder(settings)
    index = VectorIndex.load(settings.index_dir, embedder)
    return RagPipeline(index, embedder, build_chat(settings), settings.top_k, settings.min_score)


def _response(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(payload, ensure_ascii=False),
    }
