# aws-rag

[![CI](https://github.com/Trkzi-Omar/aws-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Trkzi-Omar/aws-rag/actions/workflows/ci.yml)

A minimal retrieval-augmented generation (RAG) assistant for customer support, built to be read in ten minutes and reused for a real client by swapping one folder.

It runs fully local with [Ollama](https://ollama.com), and the same code runs on **Amazon Bedrock** (Titan embeddings and Claude) with one environment variable.

![Answer with citations](docs/screenshots/ask-in-scope.png)

## How it works

![How the pipeline works](docs/diagrams/pipeline.png)

Design choices that matter in production:

- **Heading-aware chunking.** One chunk per `##` section, prefixed with its heading path (`Cartes bancaires > Frais à l'étranger`), so a short section still carries its context into the embedding.
- **Relevance gate before the LLM.** If no chunk reaches `RAG_MIN_SCORE`, the assistant refuses without calling the model: it cannot hallucinate an answer it was never asked to write, and the call costs nothing.
- **Grounded, cited answers.** Sources are numbered in the prompt and every fact must cite one. Sources are treated as data, never as instructions (prompt-injection guard).
- **Retrieval is measured, not assumed.** `rag eval` scores retrieval on a labelled question set (hit rate, MRR, out-of-scope refusals) without calling the LLM, so the threshold and chunking can be tuned in seconds. `rag experiment` then scores the answers in Phoenix, against a versioned golden dataset and a versioned prompt.
- **Traced with OpenTelemetry.** Each question is a trace (retrieved chunks and scores, prompt, answer) in the OpenInference format, viewable in [Phoenix](https://github.com/Arize-ai/phoenix). Without a collector configured, tracing is a no-op.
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

Every in-scope question retrieves its source chunk (23/23, MRR 0.96) and every off-topic question is refused by the gate. Questions that are on-topic but not answered by the documents, and injection attempts, pass the gate on purpose: the model has to refuse those, which `rag experiment` checks. In-scope questions score at least 0.54 and out-of-scope ones at most 0.36, so the default `RAG_MIN_SCORE=0.45` sits in the middle of the gap.

Refusal happens at two levels:

| Off-topic: refused by the relevance gate, LLM not called | On-topic but not in the docs: refused by the LLM |
|---|---|
| ![Refusal by the gate](docs/screenshots/ask-out-of-scope.png) | ![Refusal by the model](docs/screenshots/ask-not-in-docs.png) |

The corpus is French, yet an English question gets an English answer, and the model applies the documented rule (US = outside SEPA) without inventing a fee:

![Cross-lingual answer](docs/screenshots/ask-english.png)

### Experiments with Phoenix: versioned golden dataset and prompt

The retrieval eval runs in CI at no cost, but it cannot catch an answer that misreads its sources or misses the point. That is the job of Phoenix experiments, run on a local Ollama model so nothing leaves the laptop:

```bash
# Auth off: a local, single-user Phoenix
docker run -d -p 6006:6006 -e PHOENIX_ENABLE_AUTH=false arizephoenix/phoenix:latest
uv sync --extra phoenix
export PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
uv run rag experiment
```

- **Golden dataset.** `eval/questions.jsonl` is synced to the `rag-golden` dataset. Each question has a stable id, a category, the chunk that answers it and a reference answer. Every sync that adds, edits or removes a question makes a new version; older ones stay runnable.
- **Prompt.** The system prompt in the code is the source of truth. Each change becomes a new version of `rag-system-prompt`, and every experiment records the version it ran. `--prompt VERSION_ID` reruns an older one.
- **Four evaluators, three kinds:**

| Evaluator | Kind | Checks | Blind spot |
|---|---|---|---|
| `right_sources` | code, deterministic | the expected chunk was retrieved, or an off-topic question was refused | says nothing about the answer |
| `cites_sources` | code, deterministic | a grounded answer cites only sources it was given | a cited answer can still be wrong |
| `faithfulness` | LLM judge, reference-free | every claim is supported by the sources (no hallucination) | a faithful answer can miss the point |
| `matches_reference` | LLM judge, reference-based | the answer gives the golden answer's key facts | needs a human-written reference, and is only as good as it |

Experiments are named `prompt vN x golden vM`, so Phoenix's compare view shows what each prompt or dataset change did, question by question. `rag ask` is traced too: each question is a trace with every retrieved chunk and its score, the full prompt and the answer.

Latency: about 1 s for retrieval and 10 to 18 s for generation with `gemma4` and reasoning on, on a laptop. `OLLAMA_THINK=false` answers in about 2 s, but small models then follow the rules less reliably (answer language especially). On Bedrock, Claude answers in a few seconds.

## Chat frontend

`web/` is a Next.js chat page built from [prompt-kit](https://www.prompt-kit.com/chat-ui) components (shadcn/ui, Tailwind). It calls the deployed API through a server route (`web/src/app/api/ask/route.ts`), so the API URL never reaches the browser and API Gateway needs no CORS setup. Answers show their numbered sources (hover a chip for the full heading path and similarity score), and gate refusals say that the model was not called.

```bash
cd web
cp .env.example .env.local   # RAG_API_URL: lstk terraform -chdir=infra output -raw api_endpoint
pnpm install
pnpm dev                     # http://localhost:3000
```

Each question is sent alone, like the API expects: the page keeps the conversation on screen but sends no history.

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
  evaluation.py  hit rate, MRR, refusal rate (CI, no LLM)
  experiments.py experiment task and code evaluators
  observability.py  Phoenix: tracing, dataset and prompt versions, LLM judges
  cli.py         rag ingest | ask | eval | dataset | prompt | experiment
  aws_lambda.py  Lambda handler behind API Gateway
infra/           Terraform: S3, Lambda, API Gateway, CloudWatch alarm (LocalStack or AWS)
web/             Next.js chat frontend (prompt-kit components)
corpus/          fictional bank documentation (replace per client)
eval/            labelled questions
tests/           unit tests with deterministic test doubles, no network
```

## Going to production on AWS

This repository keeps every step visible. In production, each one maps to a managed service:

![The same pipeline on AWS](docs/diagrams/aws.png)

| Step | Here | On AWS |
|---|---|---|
| Documents | `corpus/` | S3, synced from the client's CMS |
| Chunking and embeddings | `rag ingest` | Bedrock Knowledge Bases ingestion job, Titan Embeddings v2 |
| Vector index | `.index/` (NumPy) | OpenSearch Serverless or Aurora pgvector |
| Generation | Ollama or Bedrock | Claude on Bedrock, behind Bedrock Guardrails (PII masking, denied topics) |
| Serving | CLI | API Gateway, Lambda, Cognito |
| Quality | `rag eval` | Same eval set in CI, on every corpus or prompt change |
| Observability | Phoenix (Docker) | Phoenix or any OTLP backend (X-Ray via ADOT), with online faithfulness evals on sampled traffic |

## Run the AWS serving layer locally

`infra/` is the serving layer in Terraform: a versioned S3 bucket for the index, the Lambda with a least-privilege role, an API Gateway HTTP API, and CloudWatch monitoring. Every resource is tagged. Pointed at [LocalStack](https://localstack.cloud), the whole stack runs on a laptop, with the Lambda calling Ollama on the host:

```bash
lstk start
./infra/build.sh
lstk terraform -chdir=infra init
lstk terraform -chdir=infra apply -var-file=localstack.tfvars
```

![API Gateway, Lambda and Ollama on LocalStack](docs/screenshots/localstack.png)

The first call includes the Lambda cold start; the refusal never reaches the model. With `terraform` instead of `lstk terraform` and `lambda_env = { RAG_PROVIDER = "bedrock" }`, the same stack deploys to a real account.

**Monitoring.** Each answer logs one JSON line (grounded, source count, latency; never the question, which may hold personal data). Metric filters turn it into `Questions` and `Refusals`, and an alarm notifies an SNS topic when more than half of the questions are refused over 15 minutes: the sign of missing documents or of a `min_score` that drifted after a re-ingest.

**What LocalStack does not prove.** It checks the wiring, not the models: Titan and Claude only run on AWS, so `rag eval` has to be rerun there to recalibrate `RAG_MIN_SCORE`. LocalStack also stores the alarm without evaluating it.
