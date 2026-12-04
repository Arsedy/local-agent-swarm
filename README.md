# local-agent-swarm

> **Self-Directed AI Systems Learning Blueprint**
>
> This repository is an open-source reference architecture and personal R&D exploration into **hybrid cloud-local multi-agent software engineering systems** — built to deeply study and document how modern local inference, KV prefix caching, dual-track hybrid RAG, distributed locking, and isolated worker sandboxes fit together in production.
>
> *Hardware note:* The full 4-worker runtime targets a 64GB Apple Silicon host (or a 16GB `dev-light` setup). If your current machine cannot run local 35B MoE (or any other higher weights) weights yet, you can still explore the entire architecture, inspect every prompt and container boundary, and step through live simulated pipelines using the **[Interactive 3D Pipeline Visualizer (`docs/index.html`)](./docs/index.html)**.

---

## Interactive 3D Architecture & Pipeline Visualizer

Open [`docs/index.html`](./docs/index.html) directly in any browser (or serve it via `make demo-ui` / GitHub Pages from `/docs`) to explore:
- **3D Isometric Docker Cubes** for `rag-gateway`, `qdrant`, `mind-db`, `event-bus`, `./prompts:ro`, and horizontally scaled `worker-1..4` containers alongside the Cloud Gemini Orchestrator and Native Host Metal Inference layer.
- **Step-by-step animated pipeline playback** across 3 modes:
  1. *Happy Path: JWT Refresh Token Rotation* (DAG planning -> parallel worktrees -> hybrid RAG -> `ruff`/`pytest` -> handover -> `git diff` audit).
  2. *Lock Contention & 3-Retry `BLOCKED` Escalation* (Redis `SET NX EX` backoff + deterministic failure cap + Gemini `swarm resolve`).
  3. *Custom Goal Prompt Simulator* (type your own engineering goal and watch mock DAG decomposition, KV prefix-cache assembly, and worker payloads adapt live).
- **Deep-dive inspector panels** for Prefix-Cache KV ordering, Shared Mind Postgres + Redis Streams/Locks, Dense+BM25 RRF -> Reranker funnel, and Worktree Context Hygiene.

---

## Core Architectural Principles

1. **No GPU Models Inside Docker:** LLM (`Qwen4-35B-A3B`), Embedding (`Qwen3-Embedding-0.6B`), and Reranker (`Qwen3-Reranker-0.6B`) run natively on the macOS Apple Silicon host via Metal (`oMLX`, `llama-server`, or `Ollama`) at `http://host.docker.internal:8000/v1`. Docker containers connect via `extra_hosts: ["host.docker.internal:host-gateway"]` and our pluggable [`shared/inference_client.py`](./shared/inference_client.py) (with automatic `/v1/rerank` -> prompt-scoring fallback).
2. **Centralized Read-Only Prompts:** All system prompts live in [`prompts/`](./prompts) and are mounted `:ro` into both `rag-gateway` and `worker`.
3. **Prefix-Cache Friendly Prompt Assembly:** Every worker LLM call in [`worker/agent_loop.py`](./worker/agent_loop.py) strictly orders messages as:
   - `[0]` Static System Prompt ([`prompts/worker_shared_prefix.md`](./prompts/worker_shared_prefix.md)) — byte-for-byte identical across all workers for maximal KV cache reuse.
   - `[1]` Shared Project Architecture Summary (fetched once per sprint from Postgres via Gateway).
   - `[2]` Dynamic Task Payload (task card + dependency handover notes + top-5 reranked RAG chunks).
4. **Zero Direct DB Access for Workers:** Workers have **no** PostgreSQL or Qdrant drivers or credentials. They talk exclusively to `http://rag-gateway:8080/mcp` (MCP Streamable HTTP tools), `redis://event-bus:6379` (Streams + locks), and `INFERENCE_BASE_URL`.
5. **Context Hygiene:** Workers reset their in-memory conversation array (`messages.clear()`) in a `finally:` block immediately after calling `complete_task` or `escalate_blocked`. No raw multi-turn chat logs are ever shared between agents.

---

## Repository Structure

```text
local-agent-swarm/
├── docker-compose.yml          # qdrant, mind-db, event-bus, rag-gateway, scalable worker
├── .env.example                # dev-light (16GB) & prod-64gb (64GB Mac mini) presets
├── Makefile                    # up, down, scale N=4, ingest, logs, status, demo-ui
├── pyproject.toml              # Installs `swarm` CLI
├── sql/init.sql                # Postgres Shared Mind schema (tasks, handover_notes, indexed_files)
├── prompts/                    # Mounted read-only into gateway & workers
│   ├── orchestrator_system.md
│   ├── worker_shared_prefix.md
│   └── handover_template.md
├── shared/
│   └── inference_client.py     # Pluggable OpenAI + /rerank + prompt_score fallback client
├── gateway/                    # FastAPI + FastMCP Streamable HTTP Gateway
│   ├── config.py
│   ├── mind.py                 # Postgres CRUD, DAG promotion, Redis Streams & SET NX EX locks
│   ├── ingest.py               # SHA-256 incremental + Tree-sitter AST + Dense/BM25 Qdrant upsert
│   ├── retrieval.py            # RRF fusion (top 30) -> Host Reranker (top 5, ~3.5K tokens max)
│   ├── workspace.py            # Safe path-checked worktree I/O, ruff+pytest, git diff & merge
│   ├── mcp_tools.py            # 7 MCP tools exposed at /mcp
│   ├── main.py                 # Bearer-authenticated REST + /mcp entrypoint
│   └── Dockerfile
├── worker/                     # Horizontally scalable isolated worker containers
│   ├── agent_loop.py           # Redis consumer group + git worktree + Prefix-Cache + MCP loop
│   ├── requirements.txt        # Strictly zero Postgres/Qdrant dependencies
│   └── Dockerfile
├── orchestrator/
│   └── cli.py                  # External PC `swarm` CLI (plan, watch, resolve, review)
├── scripts/
│   ├── check_host_inference.sh # Verifies /v1/models, /v1/embeddings, /v1/rerank
│   └── install_git_hook.sh     # Post-commit hook calling POST /ingest on changed files
├── sample_repo/                # Minimal Python repo for out-of-the-box testing
└── docs/                       # Zero-dependency 3D isometric interactive pipeline visualizer
    ├── index.html
    ├── styles.css
    └── app.js
```

---

## Quick Start (When Target Hardware Is Ready)

### 1. Native macOS Apple Silicon Host Inference
Start your native Metal inference server listening on port `8000` (for example `oMLX` or `llama-server`) serving:
- Worker LLM: `Qwen4-35B-A3B` (or `qwen2.5-coder:7b` for `dev-light`)
- Embedding: `Qwen3-Embedding-0.6B`
- Reranker: `Qwen3-Reranker-0.6B`

Verify reachability from the host:
```bash
bash scripts/check_host_inference.sh
```

### 2. Configure Environment & Boot Docker Infrastructure
```bash
cp .env.example .env
# Edit .env: pick dev-light or prod-64gb preset, set GEMINI_API_KEY and GATEWAY_API_KEY
make up
```
Scale workers horizontally at any time:
```bash
make scale N=4
```

### 3. Index Target Repository & Install Post-Commit Hook
```bash
make ingest
bash scripts/install_git_hook.sh ./sample_repo
```

### 4. Run the Cloud Orchestrator CLI From an External PC (LAN / Tailscale)
```bash
pip install -e .
export GATEWAY_URL=http://<mac-mini-tailscale-ip>:8080
export GATEWAY_API_KEY=<your-token>
export GEMINI_API_KEY=<your-gemini-key>

swarm plan "Add discount tier validation to calculate_quote with unit tests"
swarm watch
# If any task hits 3 verification failures:
swarm resolve <task_id>
# Once all tasks are DONE:
swarm review
```
