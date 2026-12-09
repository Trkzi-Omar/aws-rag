# aws-rag

A minimal retrieval-augmented generation (RAG) assistant for customer support, built to be read in ten minutes and reused for a real client by swapping one folder.

It runs fully local with [Ollama](https://ollama.com), and the same code runs on **Amazon Bedrock** (Titan embeddings and Claude) with one environment variable.

![Answer with citations](docs/screenshots/ask-in-scope.png)

## How it works

```mermaid
flowchart LR
    subgraph Ingest["rag ingest (offline)"]
        D[Markdown docs] --> C[Chunk per section<br/>+ heading path] --> E1[Embed] --> I[(Vector index)]
    end
    subgraph Ask["rag ask (online)"]
        Q[Question] --> E2[Embed] --> S[Top-k cosine search] --> G{score ≥ min_score?}
        G -- no --> R[Refuse, model not called]
        G -- yes --> P[Prompt with numbered sources] --> L[LLM] --> A[Answer with citations]
    end
    I -.-> S
```

Design choices that matter in production:

- **Heading-aware chunking.** One chunk per `##` section, prefixed with its heading path (`Cartes bancaires > Frais à l'étranger`), so a short section still carries its context into the embedding.
- **Relevance gate before the LLM.** If no chunk reaches `RAG_MIN_SCORE`, the assistant refuses without calling the model: it cannot hallucinate an answer it was never asked to write, and the call costs nothing.
- **Grounded, cited answers.** Sources are numbered in the prompt and every fact must cite one. Sources are treated as data, never as instructions (prompt-injection guard).
- **Retrieval is measured, not assumed.** `rag eval` scores retrieval on a labelled question set (hit rate, MRR, out-of-scope refusals) without calling the LLM, so the threshold and chunking can be tuned in seconds.
- **No silent index corruption.** The index records which embedding model built it and refuses to load with another one.
- **Swappable providers.** `Embedder` and `ChatModel` are two small protocols: Ollama for local work, Bedrock for production.

## Quickstart

```bash
ollama pull bge-m3 && ollama pull gemma4
uv sync
uv run rag ingest
uv run rag ask "J'ai perdu ma carte, que dois-je faire ?"
uv run rag eval
```

On AWS, with Bedrock model access enabled and credentials in the default chain:

```bash
uv sync --extra bedrock
RAG_PROVIDER=bedrock uv run rag ingest
RAG_PROVIDER=bedrock uv run rag ask "Combien coûte un virement international ?"
```

All settings are environment variables, listed in [`.env.example`](.env.example).

## Results

On the bundled corpus (a fictional retail bank, 6 documents, 20 chunks), with `bge-m3`:

![Retrieval evaluation](docs/screenshots/eval.png)

Every in-scope question retrieves its source chunk (17/17, MRR 0.97) and every out-of-scope question is refused. In-scope questions score at least 0.54 and out-of-scope ones at most 0.36, so the default `RAG_MIN_SCORE=0.45` sits in the middle of the gap.

Refusal happens at two levels:

| Off-topic: refused by the relevance gate, LLM not called | On-topic but not in the docs: refused by the LLM |
|---|---|
| ![Refusal by the gate](docs/screenshots/ask-out-of-scope.png) | ![Refusal by the model](docs/screenshots/ask-not-in-docs.png) |

The corpus is French, yet an English question gets an English answer, and the model applies the documented rule (US = outside SEPA) without inventing a fee:

![Cross-lingual answer](docs/screenshots/ask-english.png)

Latency: about 1 s for retrieval and 10 to 18 s for generation with `gemma4` and reasoning on, on a laptop. `OLLAMA_THINK=false` answers in about 2 s, but small models then follow the rules less reliably (answer language especially). On Bedrock, Claude answers in a few seconds.

## Reuse it for a client

1. Replace the Markdown files in `corpus/` with the client's documentation.
2. Write 20 to 50 real customer questions in `eval/questions.jsonl`, each with the chunk id that answers it, plus a few out-of-scope ones (`"expected": null`).
3. Run `rag ingest` then `rag eval`, and set `RAG_MIN_SCORE` between the scores of the two groups.
4. Adapt `SYSTEM_PROMPT` in [`src/rag/pipeline.py`](src/rag/pipeline.py) to the client's tone and compliance rules.

## Layout

```
src/rag/
  chunking.py    Markdown to heading-scoped chunks
  providers.py   Ollama and Bedrock embedding and chat backends
  index.py       persisted cosine index, embedder consistency check
  pipeline.py    retrieve, relevance gate, prompt, generate
  evaluation.py  hit rate, MRR, refusal rate
  cli.py         rag ingest | ask | eval
corpus/          fictional bank documentation (replace per client)
eval/            labelled questions
tests/           unit tests with deterministic test doubles, no network
```

## Going to production on AWS

This repository keeps every step visible. In production, each one maps to a managed service:

| Step | Here | On AWS |
|---|---|---|
| Documents | `corpus/` | S3, synced from the client's CMS |
| Chunking and embeddings | `rag ingest` | Bedrock Knowledge Bases ingestion job, Titan Embeddings v2 |
| Vector index | `.index/` (NumPy) | OpenSearch Serverless or Aurora pgvector |
| Generation | Ollama or Bedrock | Claude on Bedrock, behind Bedrock Guardrails (PII masking, denied topics) |
| Serving | CLI | API Gateway, Lambda, Cognito |
| Quality | `rag eval` | Same eval set in CI, on every corpus or prompt change |
