# RAG-Decision-System

[![CI](https://github.com/Cappuccino-san/RAG-Decision-System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Cappuccino-san/RAG-Decision-System/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Cappuccino-san/RAG-Decision-System)](https://github.com/Cappuccino-san/RAG-Decision-System/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG-Decision-System** is a policy and compliance decision engine that ingests governance documents, retrieves relevant clauses via semantic search, and returns a structured verdict (`approve`, `flag`, or `reject`) with inline citations and a calibrated confidence score. Built on FastAPI and Pydantic v2, it enforces deterministic schema validation and reproducible offline/online evaluation rather than ungrounded chat responses.

## Key Systems / Features

- **Structured Decision Engine**: Outputs typed `approve` / `flag` / `reject` verdicts with rationale, cited policy clauses, and calibrated confidence scores via Pydantic v2 models.
- **Semantic Retrieval & Vector Indexing**: Supports local embeddings (`sentence-transformers`) and vector storage (`chromadb`) alongside optional LLM-backed reasoning (`langchain`, `langchain-openai`).
- **FastAPI Service & CLI**: Exposes REST endpoints via Uvicorn and a `rag-demo` CLI entrypoint for quick local evaluation.
- **Containerized Deployment**: Includes a production-ready `Dockerfile` for reproducible builds.

## Quick Start / Installation

```bash
git clone https://github.com/Cappuccino-san/RAG-Decision-System.git
cd RAG-Decision-System/rag-decision-system/rag-decision-system

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
rag-demo
```

To run the FastAPI server:

```bash
uvicorn rag_decision_system.api:app --reload
```

## Verification / Testing

All changes are gated by GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) on `push` to `main` and `pull_request`:

- **Linting**: `ruff check .`
- **Test Suite**: `pytest -q`
- **Package Build**: `python -m build --no-isolation`

Run locally:

```bash
cd rag-decision-system/rag-decision-system
ruff check .
pytest -q
```

## Latest Release Highlights (`v0.1.0`)

- Initial public release with structured `approve` / `flag` / `reject` decision pipeline, FastAPI service, and `rag-demo` CLI.
- Automated CI/CD pipeline with Ruff linting, pytest verification, and Python package build checks.
- Repository governance: MIT `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, PR/issue templates, and weekly Dependabot updates.

## Roadmap

- **v0.2.0**: Hybrid retrieval (BM25 + dense embeddings) and cross-encoder reranking.
- **v0.3.0**: Expanded evaluation harness with calibration metrics and adversarial policy test cases.
- **v1.0.0**: Production-hardened API with observability, rate limiting, and versioned policy snapshots.
