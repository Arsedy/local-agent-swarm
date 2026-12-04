/* Zero-dependency interactive 3D architecture & pipeline simulator for local-agent-swarm */
(function () {
  "use strict";

  const CUBE_METADATA = {
    orchestrator: {
      title: "orchestrator (External PC CLI + Gemini API)",
      badge: "CLOUD API",
      desc: "Runs on an external PC over LAN/Tailscale via `swarm plan|watch|resolve|review`. Never reads the whole repository; sees only compact project summary, file tree, handover notes, BLOCKED logs, and final git diffs.",
      constraints: [
        "Outputs atomic task DAG JSON with non-overlapping target_files.",
        "Resolves 3-retry BLOCKED escalations without touching local inference.",
        "Audits aggregated branch diffs before human-confirmed merge to main."
      ]
    },
    "host-inference": {
      title: "host-inference (Native macOS Apple Silicon Metal)",
      badge: "NATIVE HOST :8000",
      desc: "Runs outside Docker directly on macOS Metal (oMLX, llama-server, or Ollama) serving Qwen4-35B-A3B, Qwen3-Embedding-0.6B, and Qwen3-Reranker-0.6B.",
      constraints: [
        "Zero GPU weights inside Docker containers.",
        "Docker accesses host via http://host.docker.internal:8000/v1 (extra_hosts: host-gateway).",
        "Pluggable InferenceClient supports native /v1/rerank or prompt-scoring fallback."
      ]
    },
    "rag-gateway": {
      title: "rag-gateway (FastAPI + FastMCP :8080)",
      badge: "DOCKER GATEWAY",
      desc: "Unified control plane exposing Bearer-authenticated REST endpoints (/ingest, /tasks, /status, /repo/*) and Streamable HTTP MCP tools at /mcp.",
      constraints: [
        "Mounts ./prompts:/app/prompts:ro and /workspace/repo + /workspace/worktrees.",
        "Executes Dual-Track Hybrid RAG (Dense + BM25 RRF Top 30 -> Reranker Top 5).",
        "Validates <=10-line handover notes and promotes dependent TODO tasks to READY."
      ]
    },
    qdrant: {
      title: "qdrant (Vector + Sparse BM25 Store)",
      badge: "DOCKER VECTOR DB",
      desc: "Stores AST-chunked code snippets with both 1024-d dense embeddings and BM25 sparse vectors for Reciprocal Rank Fusion.",
      constraints: [
        "Only rag-gateway connects to Qdrant; workers have zero direct access.",
        "Atomic per-file delete + upsert prevents stale chunks on file edits."
      ]
    },
    "mind-db": {
      title: "mind-db (PostgreSQL 16 Shared Mind)",
      badge: "DOCKER BLACKBOARD",
      desc: "Source of truth for project_summary, tasks DAG states, structured handover_notes, and SHA-256 indexed_files hashes.",
      constraints: [
        "Worker containers hold zero PostgreSQL credentials or drivers.",
        "Transactional promotion moves TODO -> READY once all depends_on are DONE."
      ]
    },
    "event-bus": {
      title: "event-bus (Redis 7 AOF Streams & Locks)",
      badge: "DOCKER EVENT BUS",
      desc: "Dispatches tasks via Redis Stream `tasks:ready` (consumer group `swarm-workers`) and coordinates distributed file locks (`SET lock:<path> <worker> NX EX 600`).",
      constraints: [
        "Sorted multi-file lock acquisition with atomic rollback on contention.",
        "Lua compare-and-delete ensures workers only release locks they own."
      ]
    },
    worker: {
      title: "worker-N (Scalable Isolated Agent Container)",
      badge: "DOCKER WORKER",
      desc: "Horizontally scalable (--scale worker=N). Consumes tasks:ready, creates isolated git worktree `agent/<worker>/<task>`, and runs bounded MCP tool loops.",
      constraints: [
        "Zero Postgres or Qdrant credentials or libraries.",
        "Strict Prefix-Cache prompt order: [0] Static -> [1] Summary -> [2] Dynamic.",
        "Clears conversation memory completely (messages.clear()) after every task."
      ]
    }
  };

  const STATIC_PROMPT_PREVIEW = `# Autonomous Coding Worker — Static Shared System Prefix
1. Search Before Editing: Always call search_code before modifying code.
2. Read Before Writing: Never guess or fabricate file contents.
3. Minimal Scoped Edits: Touch only target_files and coupled tests.
4. Verify Every Write: Call run_tests (ruff check + pytest).
5. Bounded Fix Loop: Max 3 attempts -> escalate_blocked.
6. Context Hygiene: Memory wiped after complete_task / escalate_blocked.`;

  function buildCustomScenario(goalText) {
    const cleanGoal = (goalText || "Add rate-limiting middleware with Redis sliding window").trim();
    const slug = cleanGoal
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 22) || "custom-goal";

    const summary = `# Project Architecture Summary\n- Goal: ${cleanGoal}\n- Runtime: FastAPI + Redis + Pytest + Ruff\n- Invariant: Keep modules small, typed, and unit-tested.`;

    const tasks = [
      { id: "t1-core-logic", title: `Implement core module for ${slug}`, status: "TODO", worker: "-", files: ["app/feature_core.py", "tests/test_feature_core.py"], deps: [] },
      { id: "t2-config-schema", title: "Add typed config & validation", status: "TODO", worker: "-", files: ["app/feature_config.py", "tests/test_feature_config.py"], deps: [] },
      { id: "t3-route-wiring", title: "Wire feature into API boundary", status: "TODO", worker: "-", files: ["app/router.py", "tests/test_router.py"], deps: ["t1-core-logic", "t2-config-schema"] }
    ];

    return createScenarioSteps({
      goal: cleanGoal,
      summary,
      baseTasks: tasks,
      isBlockedScenario: false
    });
  }

  function createScenarioSteps(cfg) {
    const cloneTasks = (overrides) =>
      cfg.baseTasks.map((t) => Object.assign({}, t, overrides[t.id] || {}));

    const goal = cfg.goal;
    const summary = cfg.summary;

    const ragChunks = [
      { file: "app/math_service.py", lines: "L14-L32", rrf: 0.031, rerank: 0.94, text: "def calculate_quote(units: int, unit_price: float, fee_rate: float = 0.05) -> RateQuote:\n    if units < 0:\n        raise ValueError('units must be non-negative')" },
      { file: "gateway/mind.py", lines: "L252-L275", rrf: 0.028, rnk: 0.89, rerank: 0.89, text: "ok = await r.set(key, worker_id, nx=True, ex=LOCK_TTL_SECONDS)\nif not ok:\n    return False" },
      { file: "tests/test_math_service.py", lines: "L6-L18", rrf: 0.024, rerank: 0.81, text: "def test_calculate_quote_standard() -> None:\n    quote = calculate_quote(units=4, unit_price=25.0, fee_rate=0.1)" }
    ];

    if (cfg.isBlockedScenario) {
      return [
        {
          short: "1. Plan DAG",
          title: "Gemini Plans Task DAG (Overlapping File Edge Case)",
          desc: "External orchestrator receives only compact project_summary + repo tree and decomposes tasks into Postgres + Redis.",
          activeCubes: ["orchestrator", "rag-gateway", "mind-db", "event-bus"],
          links: [
            { from: "orchestrator", to: "rag-gateway", label: "POST /tasks (DAG)" },
            { from: "rag-gateway", to: "mind-db", label: "INSERT tasks" },
            { from: "rag-gateway", to: "event-bus", label: "XADD tasks:ready" }
          ],
          packetTitle: "POST /tasks -> rag-gateway",
          packetProto: "HTTPS JSON",
          packetPayload: JSON.stringify({
            parent_goal_id: "goal-lock-demo",
            tasks: cfg.baseTasks.map((t) => ({ id: t.id, target_files: t.files, depends_on: t.deps }))
          }, null, 2),
          kvHit: 0,
          dynamicPreview: "Waiting for worker pickup...",
          tasks: cloneTasks({ "t1-token-store": { status: "READY" }, "t2-auth-guard": { status: "READY" }, "t3-integration": { status: "TODO" } }),
          locks: [],
          streamDepth: "tasks:ready = 2 | consumer group = swarm-workers",
          handovers: [],
          ragQuery: "Pending worker search_code",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "Workers idle — context window empty (0 tokens).",
          worktrees: [],
          testStatus: "IDLE",
          testLog: "No test runs yet."
        },
        {
          short: "2. Lock Contention",
          title: "Redis Lock Contention & Backoff Re-Queue",
          desc: "worker-1 acquires lock:app/auth.py; worker-2 collides on the same file, rolls back, and re-queues with backoff.",
          activeCubes: ["worker-1", "worker-2", "event-bus"],
          links: [
            { from: "event-bus", to: "worker-1", label: "SET NX OK (TTL 600s)" },
            { from: "worker-2", to: "event-bus", label: "NX COLLISION -> re-queue", tone: "warn" }
          ],
          packetTitle: "Redis Distributed File Lock Check",
          packetProto: "REDIS SET NX EX 600",
          packetPayload: `worker-1> SET lock:app/auth.py worker-1 NX EX 600 -> OK\nworker-2> SET lock:app/auth.py worker-2 NX EX 600 -> (nil) CONTENTION\nworker-2> XACK tasks:ready + sleep(2.5s) + XADD tasks:ready {task_id: t2-auth-guard}`,
          kvHit: 76,
          dynamicPreview: "Task: t1-token-store | Branch: agent/worker-1/t1-token-store",
          tasks: cloneTasks({
            "t1-token-store": { status: "IN_PROGRESS", worker: "worker-1" },
            "t2-auth-guard": { status: "READY", worker: "re-queued" },
            "t3-integration": { status: "TODO" }
          }),
          locks: [{ path: "app/auth.py", owner: "worker-1", ttl: 594 }],
          streamDepth: "tasks:ready = 1 (t2-auth-guard backed off)",
          handovers: [],
          ragQuery: "search_code('token store rotation')",
          ragChunks,
          hygieneTokens: 2150,
          hygieneCaption: "worker-1 holds active task context (2.1K tokens); worker-2 never starts until lock clears.",
          worktrees: ["worker-1 -> agent/worker-1/t1-token-store"],
          testStatus: "RUNNING",
          testLog: "Preparing isolated worktree..."
        },
        {
          short: "3. Hybrid RAG",
          title: "Dual-Track Hybrid RAG (30 RRF -> 5 Reranked)",
          desc: "rag-gateway embeds the query on macOS Metal host, fuses Dense + BM25 in Qdrant, and reranks top 30 down to 5.",
          activeCubes: ["worker-1", "rag-gateway", "qdrant", "host-inference"],
          links: [
            { from: "worker-1", to: "rag-gateway", label: "MCP search_code" },
            { from: "rag-gateway", to: "host-inference", label: "Qwen3-Embed + Rerank" },
            { from: "rag-gateway", to: "qdrant", label: "RRF Top 30" }
          ],
          packetTitle: "MCP Tool Call: search_code",
          packetProto: "Streamable HTTP /mcp",
          packetPayload: JSON.stringify({
            method: "tools/call",
            params: { name: "search_code", arguments: { query: "refresh token rotation signature", top_k: 5 } }
          }, null, 2),
          kvHit: 81,
          dynamicPreview: "Task: t1-token-store\nTop-5 Reranked Chunks injected into [2] Dynamic Payload.",
          tasks: cloneTasks({
            "t1-token-store": { status: "IN_PROGRESS", worker: "worker-1" },
            "t2-auth-guard": { status: "READY" },
            "t3-integration": { status: "TODO" }
          }),
          locks: [{ path: "app/auth.py", owner: "worker-1", ttl: 580 }],
          streamDepth: "tasks:ready = 1",
          handovers: [],
          ragQuery: "refresh token rotation signature",
          ragChunks,
          hygieneTokens: 3420,
          hygieneCaption: "Top-5 chunks capped <= 3.5K tokens to protect worker context.",
          worktrees: ["worker-1 -> agent/worker-1/t1-token-store"],
          testStatus: "PENDING",
          testLog: "Waiting for write_file..."
        },
        {
          short: "4. 3x Fail Loop",
          title: "Bounded Verification Fails 3 Times -> BLOCKED",
          desc: "worker-1 hits a missing HMAC secret edge case. After 3 failed pytest attempts (last 50 lines only), it stops and calls escalate_blocked.",
          activeCubes: ["worker-1", "rag-gateway", "mind-db", "host-inference"],
          blockedCubes: ["worker-1"],
          links: [
            { from: "worker-1", to: "host-inference", label: "3 fix attempts", tone: "danger" },
            { from: "worker-1", to: "rag-gateway", label: "MCP escalate_blocked", tone: "danger" },
            { from: "rag-gateway", to: "mind-db", label: "STATUS = BLOCKED", tone: "danger" }
          ],
          packetTitle: "MCP Tool Call: escalate_blocked",
          packetProto: "Streamable HTTP /mcp",
          packetPayload: JSON.stringify({
            task_id: "t1-token-store",
            worker_id: "worker-1",
            retry_count: 3,
            error_summary: "FAILED tests/test_auth.py::test_rotate_expired - KeyError: 'JWT_ROTATION_SECRET'"
          }, null, 2),
          kvHit: 84,
          dynamicPreview: "Attempt 3/3 failed -> deterministic stop -> escalate_blocked()",
          tasks: cloneTasks({
            "t1-token-store": { status: "BLOCKED", worker: "worker-1" },
            "t2-auth-guard": { status: "READY" },
            "t3-integration": { status: "TODO" }
          }),
          locks: [],
          streamDepth: "tasks:ready = 1 | tasks:events = task_blocked",
          handovers: [],
          ragQuery: "refresh token rotation signature",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "finally: block released Redis locks & wiped worker-1 memory back to 0 tokens!",
          worktrees: ["worker-1 -> agent/worker-1/t1-token-store (paused)"],
          testStatus: "FAILED (3/3)",
          testLog: "$ ruff check . (exit=0)\n$ pytest -q (exit=1)\nFAILED tests/test_auth.py::test_rotate_expired\nKeyError: 'JWT_ROTATION_SECRET'\n[Escalated to BLOCKED]"
        },
        {
          short: "5. Gemini Resolve",
          title: "External CLI `swarm resolve t1-token-store`",
          desc: "Gemini receives ONLY the blocked task card + compact error log (never the whole repo), diagnoses the missing fallback secret, and re-queues.",
          activeCubes: ["orchestrator", "rag-gateway", "mind-db", "event-bus"],
          links: [
            { from: "orchestrator", to: "rag-gateway", label: "POST /tasks/t1/resolve" },
            { from: "rag-gateway", to: "mind-db", label: "RESET status=READY" },
            { from: "rag-gateway", to: "event-bus", label: "XADD tasks:ready" }
          ],
          packetTitle: "Gemini Corrective Patch Plan",
          packetProto: "HTTPS JSON",
          packetPayload: JSON.stringify({
            diagnosis: "Test harness does not inject JWT_ROTATION_SECRET env var.",
            updated_description: "Read JWT_ROTATION_SECRET with os.getenv(..., 'dev-test-secret') and test explicit rotation.",
            reset_retry_count: true
          }, null, 2),
          kvHit: 0,
          dynamicPreview: "Task re-queued to Redis Stream tasks:ready",
          tasks: cloneTasks({
            "t1-token-store": { status: "READY", worker: "-" },
            "t2-auth-guard": { status: "IN_PROGRESS", worker: "worker-2" },
            "t3-integration": { status: "TODO" }
          }),
          locks: [{ path: "app/guard.py", owner: "worker-2", ttl: 590 }],
          streamDepth: "tasks:ready = 1 (t1-token-store)",
          handovers: [],
          ragQuery: "refresh token rotation signature",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "Clean slate before re-execution (0 tokens).",
          worktrees: ["worker-2 -> agent/worker-2/t2-auth-guard"],
          testStatus: "RESOLVED",
          testLog: "Awaiting re-run of t1-token-store."
        },
        {
          short: "6. Re-Run Pass",
          title: "Fresh Worker Passes Verification & Commits",
          desc: "A fresh worker picks up the clarified task, passes ruff + pytest on attempt 1, commits to worktree, and writes <=10-line handover.",
          activeCubes: ["worker-1", "host-inference", "rag-gateway", "mind-db"],
          links: [
            { from: "worker-1", to: "host-inference", label: "Prefix-Cached LLM" },
            { from: "worker-1", to: "rag-gateway", label: "MCP complete_task" },
            { from: "rag-gateway", to: "mind-db", label: "DONE + promote t3" }
          ],
          packetTitle: "MCP Tool Call: complete_task",
          packetProto: "Streamable HTTP /mcp",
          packetPayload: JSON.stringify({
            task_id: "t1-token-store",
            test_status: "PASSED",
            changed_files: ["app/auth.py", "tests/test_auth.py"],
            promoted_tasks: ["t3-integration"]
          }, null, 2),
          kvHit: 86,
          dynamicPreview: "Task: t1-token-store (clarified by Gemini)\nVerification: PASSED",
          tasks: cloneTasks({
            "t1-token-store": { status: "DONE", worker: "worker-1" },
            "t2-auth-guard": { status: "DONE", worker: "worker-2" },
            "t3-integration": { status: "READY", worker: "-" }
          }),
          locks: [],
          streamDepth: "tasks:ready = 1 (t3-integration promoted!)",
          handovers: [
            { id: "t1-token-store", status: "PASSED", body: "- Changed Files: app/auth.py, tests/test_auth.py\n- Interfaces: rotate_refresh_token(token_id)\n- Verification: ruff pass; pytest 6 passed" },
            { id: "t2-auth-guard", status: "PASSED", body: "- Changed Files: app/guard.py\n- Interfaces: require_valid_refresh()\n- Verification: ruff pass; pytest 4 passed" }
          ],
          ragQuery: "refresh token rotation signature",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "Memory wiped to 0 tokens after complete_task.",
          worktrees: ["agent/worker-1/t1-token-store (committed)", "agent/worker-2/t2-auth-guard (committed)"],
          testStatus: "PASSED",
          testLog: "$ ruff check . (exit=0)\nAll checks passed!\n$ pytest -q (exit=0)\n10 passed in 0.42s"
        },
        {
          short: "7. Downstream",
          title: "Promoted Downstream Task Completes",
          desc: "worker-3 picks up t3-integration using only the concise handover notes + top-5 RAG chunks, passes tests, and clears memory.",
          activeCubes: ["worker-3", "host-inference", "rag-gateway", "mind-db"],
          links: [
            { from: "worker-3", to: "host-inference", label: "KV Hit 85%" },
            { from: "worker-3", to: "rag-gateway", label: "complete_task" }
          ],
          packetTitle: "Handover-Driven Integration",
          packetProto: "MCP + Redis",
          packetPayload: JSON.stringify({ task_id: "t3-integration", status: "DONE", test_status: "PASSED" }, null, 2),
          kvHit: 85,
          dynamicPreview: "Task: t3-integration\nInputs: handover notes from t1 & t2",
          tasks: cloneTasks({
            "t1-token-store": { status: "DONE", worker: "worker-1" },
            "t2-auth-guard": { status: "DONE", worker: "worker-2" },
            "t3-integration": { status: "DONE", worker: "worker-3" }
          }),
          locks: [],
          streamDepth: "tasks:ready = 0",
          handovers: [
            { id: "t3-integration", status: "PASSED", body: "- Changed Files: app/routes.py, tests/test_routes.py\n- Verification: ruff pass; pytest 14 passed" }
          ],
          ragQuery: "router auth refresh endpoint",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "All worker contexts reset to 0 tokens.",
          worktrees: ["agent/worker-3/t3-integration (committed)"],
          testStatus: "PASSED",
          testLog: "$ ruff check . (exit=0)\n$ pytest -q (exit=0)\n14 passed in 0.51s"
        },
        {
          short: "8. Audit & Sync",
          title: "Gemini `swarm review` Diff Audit & Qdrant Re-Index",
          desc: "Orchestrator audits aggregated git diffs, merges to main on confirmation, and post-commit hook re-indexes only changed files.",
          activeCubes: ["orchestrator", "rag-gateway", "qdrant", "mind-db"],
          links: [
            { from: "orchestrator", to: "rag-gateway", label: "GET /repo/diffs -> POST /merge" },
            { from: "rag-gateway", to: "qdrant", label: "Incremental SHA-256 Re-Index" }
          ],
          packetTitle: "POST /repo/merge + Incremental /ingest",
          packetProto: "HTTPS + Git Hook",
          packetPayload: JSON.stringify({
            verdict: "VERDICT: APPROVE",
            merged_branches: ["agent/worker-1/t1-token-store", "agent/worker-2/t2-auth-guard", "agent/worker-3/t3-integration"],
            reindexed_files: 5,
            skipped_unchanged: 18
          }, null, 2),
          kvHit: 86,
          dynamicPreview: "Sprint complete — main updated & Qdrant synced.",
          tasks: cloneTasks({
            "t1-token-store": { status: "DONE", worker: "worker-1" },
            "t2-auth-guard": { status: "DONE", worker: "worker-2" },
            "t3-integration": { status: "DONE", worker: "worker-3" }
          }),
          locks: [],
          streamDepth: "tasks:ready = 0 (all DONE)",
          handovers: [
            { id: "t1-token-store", status: "PASSED", body: "Rotation helper + fallback secret tested" },
            { id: "t3-integration", status: "PASSED", body: "API routes wired; 14 tests passing" }
          ],
          ragQuery: "Incremental post-commit diff sync",
          ragChunks,
          hygieneTokens: 0,
          hygieneCaption: "All workers clean at 0 tokens; Qdrant vectors match main HEAD.",
          worktrees: ["main <- merged 3 branches"],
          testStatus: "APPROVED",
          testLog: "VERDICT: APPROVE — Clean diff across 5 files; post-commit Qdrant sync complete."
        }
      ];
    }

    // Happy Path / Custom Goal 8-step trace
    const t0 = cfg.baseTasks[0].id;
    const t1 = cfg.baseTasks[1].id;
    const t2 = cfg.baseTasks[2].id;

    return [
      {
        short: "1. Plan DAG",
        title: `Gemini Decomposes Goal: "${goal.slice(0, 48)}${goal.length > 48 ? "..." : ""}"`,
        desc: "External PC CLI fetches ONLY project_summary + repo file tree from rag-gateway, asks Gemini to plan non-overlapping DAG tasks, and submits to Postgres/Redis.",
        activeCubes: ["orchestrator", "rag-gateway", "mind-db", "event-bus"],
        links: [
          { from: "orchestrator", to: "rag-gateway", label: "POST /tasks (DAG)" },
          { from: "rag-gateway", to: "mind-db", label: "INSERT tasks" },
          { from: "rag-gateway", to: "event-bus", label: "XADD tasks:ready (x2)" }
        ],
        packetTitle: "POST /tasks -> rag-gateway",
        packetProto: "HTTPS Bearer Auth",
        packetPayload: JSON.stringify({
          goal,
          tasks: cfg.baseTasks.map((t) => ({ id: t.id, target_files: t.files, depends_on: t.deps }))
        }, null, 2),
        kvHit: 0,
        dynamicPreview: "Waiting for worker pickup from Redis Stream tasks:ready...",
        tasks: cloneTasks({ [t0]: { status: "READY" }, [t1]: { status: "READY" }, [t2]: { status: "TODO" } }),
        locks: [],
        streamDepth: `tasks:ready = 2 (${t0}, ${t1})`,
        handovers: [],
        ragQuery: "Pending worker search_code",
        ragChunks,
        hygieneTokens: 0,
        hygieneCaption: "Workers idle at 0 tokens.",
        worktrees: [],
        testStatus: "IDLE",
        testLog: "Awaiting worker execution."
      },
      {
        short: "2. Locks & Tree",
        title: "Parallel Workers Claim Tasks, Redis Locks & Git Worktrees",
        desc: "worker-1 and worker-2 consume tasks:ready via swarm-workers group, acquire disjoint Redis SET NX EX 600 file locks, and spin up isolated git worktrees.",
        activeCubes: ["event-bus", "worker-1", "worker-2", "rag-gateway"],
        links: [
          { from: "event-bus", to: "worker-1", label: `${t0} + NX lock` },
          { from: "event-bus", to: "worker-2", label: `${t1} + NX lock` },
          { from: "worker-1", to: "rag-gateway", label: "POST /claim" }
        ],
        packetTitle: "Redis Consumer Group + Distributed Locks",
        packetProto: "REDIS XREADGROUP + SET NX",
        packetPayload: `worker-1> XREADGROUP GROUP swarm-workers worker-1 STREAMS tasks:ready > -> ${t0}\nworker-1> SET lock:${cfg.baseTasks[0].files[0]} worker-1 NX EX 600 -> OK\nworker-2> XREADGROUP GROUP swarm-workers worker-2 STREAMS tasks:ready > -> ${t1}\nworker-2> SET lock:${cfg.baseTasks[1].files[0]} worker-2 NX EX 600 -> OK`,
        kvHit: 75,
        dynamicPreview: `worker-1 branch: agent/worker-1/${t0}\nworker-2 branch: agent/worker-2/${t1}`,
        tasks: cloneTasks({
          [t0]: { status: "IN_PROGRESS", worker: "worker-1" },
          [t1]: { status: "IN_PROGRESS", worker: "worker-2" },
          [t2]: { status: "TODO" }
        }),
        locks: [
          { path: cfg.baseTasks[0].files[0], owner: "worker-1", ttl: 598 },
          { path: cfg.baseTasks[1].files[0], owner: "worker-2", ttl: 598 }
        ],
        streamDepth: "tasks:ready = 0 (2 in flight)",
        handovers: [],
        ragQuery: "Preparing hybrid search",
        ragChunks,
        hygieneTokens: 1200,
        hygieneCaption: "Fresh isolated task contexts initialized.",
        worktrees: [`worker-1 -> agent/worker-1/${t0}`, `worker-2 -> agent/worker-2/${t1}`],
        testStatus: "PREPARING",
        testLog: "Worktrees checked out cleanly from main."
      },
      {
        short: "3. Hybrid RAG",
        title: "Dual-Track Hybrid RAG (Dense + BM25 RRF -> Host Reranker)",
        desc: "Workers call MCP `search_code`. Gateway fetches 30 RRF candidates from Qdrant, then calls macOS host Qwen3-Reranker-0.6B to select Top 5 (<=3.5K tokens).",
        activeCubes: ["worker-1", "worker-2", "rag-gateway", "qdrant", "host-inference"],
        links: [
          { from: "worker-1", to: "rag-gateway", label: "MCP search_code" },
          { from: "rag-gateway", to: "qdrant", label: "Dense+BM25 RRF (30)" },
          { from: "rag-gateway", to: "host-inference", label: "Rerank -> Top 5" }
        ],
        packetTitle: "Hybrid Retrieval Pipeline",
        packetProto: "MCP /mcp + Qdrant + /v1/rerank",
        packetPayload: JSON.stringify({
          query: `${goal} :: ${cfg.baseTasks[0].title}`,
          rrf_candidates: 30,
          reranked_returned: 5,
          token_budget_used: 2840,
          token_budget_cap: 3500
        }, null, 2),
        kvHit: 80,
        dynamicPreview: `Task: ${t0}\nInjected Top-5 Reranked Code Chunks (2,840 tokens).`,
        tasks: cloneTasks({
          [t0]: { status: "IN_PROGRESS", worker: "worker-1" },
          [t1]: { status: "IN_PROGRESS", worker: "worker-2" },
          [t2]: { status: "TODO" }
        }),
        locks: [
          { path: cfg.baseTasks[0].files[0], owner: "worker-1", ttl: 585 },
          { path: cfg.baseTasks[1].files[0], owner: "worker-2", ttl: 585 }
        ],
        streamDepth: "tasks:ready = 0",
        handovers: [],
        ragQuery: `${goal} (${t0})`,
        ragChunks,
        hygieneTokens: 2950,
        hygieneCaption: "Top-5 reranked chunks keep prompt compact.",
        worktrees: [`agent/worker-1/${t0}`, `agent/worker-2/${t1}`],
        testStatus: "SEARCHED",
        testLog: "Workers inspecting returned chunks and calling read_file..."
      },
      {
        short: "4. Prefix Cache",
        title: "Prefix-Cache Friendly Host Inference (Qwen4-35B-A3B)",
        desc: "All workers send identical [0] Static System Prompt + [1] Project Summary before [2] Dynamic Task Payload, maximizing Apple Silicon Metal KV cache hits.",
        activeCubes: ["worker-1", "worker-2", "host-inference"],
        links: [
          { from: "worker-1", to: "host-inference", label: "KV Hit 84% -> Qwen4-35B" },
          { from: "worker-2", to: "host-inference", label: "KV Hit 84% -> Qwen4-35B" }
        ],
        packetTitle: "POST /v1/chat/completions (Ordered Prefix)",
        packetProto: "HTTP -> host.docker.internal:8000",
        packetPayload: JSON.stringify({
          model: "Qwen4-35B-A3B",
          messages_order: [
            "[0] system: prompts/worker_shared_prefix.md (KV HIT)",
            "[1] system: Shared Project Summary (KV HIT)",
            `[2] user: Task ${t0} + Top-5 Chunks (COMPUTE)`
          ],
          tool_calls: ["read_file", "write_file"]
        }, null, 2),
        kvHit: 84,
        dynamicPreview: `Task: ${t0}\nTarget Files: ${JSON.stringify(cfg.baseTasks[0].files)}\nSummary: ${summary.slice(0, 110)}...`,
        tasks: cloneTasks({
          [t0]: { status: "IN_PROGRESS", worker: "worker-1" },
          [t1]: { status: "IN_PROGRESS", worker: "worker-2" },
          [t2]: { status: "TODO" }
        }),
        locks: [
          { path: cfg.baseTasks[0].files[0], owner: "worker-1", ttl: 560 },
          { path: cfg.baseTasks[1].files[0], owner: "worker-2", ttl: 560 }
        ],
        streamDepth: "tasks:ready = 0",
        handovers: [],
        ragQuery: `${goal} (${t0})`,
        ragChunks,
        hygieneTokens: 4320,
        hygieneCaption: "Active tool-calling loop inside bounded turn budget.",
        worktrees: [`agent/worker-1/${t0}`, `agent/worker-2/${t1}`],
        testStatus: "EDITING",
        testLog: "MCP write_file applied minimal scoped patch in isolated worktrees."
      },
      {
        short: "5. Verify & Commit",
        title: "Deterministic `ruff` + `pytest` Verification & Worktree Commit",
        desc: "Each worker runs MCP `run_tests` inside its own worktree. Both pass ruff check and pytest, then commit directly to their feature branches.",
        activeCubes: ["worker-1", "worker-2", "rag-gateway"],
        links: [
          { from: "worker-1", to: "rag-gateway", label: "MCP run_tests (PASS)" },
          { from: "worker-2", to: "rag-gateway", label: "MCP run_tests (PASS)" }
        ],
        packetTitle: "MCP Tool Result: run_tests",
        packetProto: "Streamable HTTP /mcp",
        packetPayload: JSON.stringify({
          passed: true,
          ruff_exit_code: 0,
          pytest_exit_code: 0,
          tail_output: "All checks passed!\n8 passed in 0.34s"
        }, null, 2),
        kvHit: 85,
        dynamicPreview: `run_tests(${t0}) -> PASS\ngit commit -m "${t0}: ${cfg.baseTasks[0].title}"`,
        tasks: cloneTasks({
          [t0]: { status: "IN_PROGRESS", worker: "worker-1" },
          [t1]: { status: "IN_PROGRESS", worker: "worker-2" },
          [t2]: { status: "TODO" }
        }),
        locks: [
          { path: cfg.baseTasks[0].files[0], owner: "worker-1", ttl: 540 },
          { path: cfg.baseTasks[1].files[0], owner: "worker-2", ttl: 540 }
        ],
        streamDepth: "tasks:ready = 0",
        handovers: [],
        ragQuery: `${goal} (${t0})`,
        ragChunks,
        hygieneTokens: 4680,
        hygieneCaption: "Verification complete; ready to persist concise handover and clear memory.",
        worktrees: [`agent/worker-1/${t0} (committed)`, `agent/worker-2/${t1} (committed)`],
        testStatus: "PASSED",
        testLog: "$ ruff check . (exit=0)\nAll checks passed!\n\n$ pytest -q (exit=0)\n8 passed in 0.34s"
      },
      {
        short: "6. Promote DAG",
        title: "Complete Tasks, Handover Notes & Automatic DAG Promotion",
        desc: "Workers call `complete_task` with <=10-line handover notes, release Redis locks, and reset memory to 0. Postgres transaction promotes dependent task to READY.",
        activeCubes: ["worker-1", "worker-2", "rag-gateway", "mind-db", "event-bus"],
        links: [
          { from: "worker-1", to: "rag-gateway", label: "complete_task" },
          { from: "rag-gateway", to: "mind-db", label: "DONE + promote t3" },
          { from: "rag-gateway", to: "event-bus", label: `XADD ${t2}` }
        ],
        packetTitle: "Transactional DAG Promotion",
        packetProto: "Postgres TX + Redis XADD",
        packetPayload: JSON.stringify({
          completed: [t0, t1],
          promoted_to_ready: [t2],
          locks_released: [cfg.baseTasks[0].files[0], cfg.baseTasks[1].files[0]],
          worker_memory_after: "0 tokens (messages.clear())"
        }, null, 2),
        kvHit: 85,
        dynamicPreview: `Promoted ${t2} from TODO -> READY because [${t0}, ${t1}] are DONE.`,
        tasks: cloneTasks({
          [t0]: { status: "DONE", worker: "worker-1" },
          [t1]: { status: "DONE", worker: "worker-2" },
          [t2]: { status: "READY", worker: "-" }
        }),
        locks: [],
        streamDepth: `tasks:ready = 1 (${t2})`,
        handovers: [
          { id: t0, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[0].files.join(", ")}\n- Verification: ruff pass; pytest 4 passed` },
          { id: t1, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[1].files.join(", ")}\n- Verification: ruff pass; pytest 4 passed` }
        ],
        ragQuery: `${goal} (${t0})`,
        ragChunks,
        hygieneTokens: 0,
        hygieneCaption: "worker-1 & worker-2 reset conversation memory to 0 tokens!",
        worktrees: [`agent/worker-1/${t0} (done)`, `agent/worker-2/${t1} (done)`],
        testStatus: "PASSED",
        testLog: "Handover notes persisted; downstream task queued."
      },
      {
        short: "7. Downstream",
        title: `Downstream Task (${t2}) Executes With Handover Context`,
        desc: "worker-3 picks up the promoted integration task, injects concise handover notes from upstream tasks + top-5 RAG chunks, passes tests, and resets memory.",
        activeCubes: ["event-bus", "worker-3", "host-inference", "rag-gateway", "mind-db"],
        links: [
          { from: "event-bus", to: "worker-3", label: `${t2} + lock` },
          { from: "worker-3", to: "host-inference", label: "KV Hit 86%" },
          { from: "worker-3", to: "rag-gateway", label: "complete_task" }
        ],
        packetTitle: `Downstream Execution: ${t2}`,
        packetProto: "MCP + Prefix-Cache",
        packetPayload: JSON.stringify({
          task_id: t2,
          worker_id: "worker-3",
          handover_inputs: [t0, t1],
          test_status: "PASSED"
        }, null, 2),
        kvHit: 86,
        dynamicPreview: `Task: ${t2}\nIncludes handover notes from ${t0} & ${t1} (no raw chat logs).`,
        tasks: cloneTasks({
          [t0]: { status: "DONE", worker: "worker-1" },
          [t1]: { status: "DONE", worker: "worker-2" },
          [t2]: { status: "DONE", worker: "worker-3" }
        }),
        locks: [],
        streamDepth: "tasks:ready = 0 (all DONE)",
        handovers: [
          { id: t0, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[0].files.join(", ")}\n- Verification: ruff pass; pytest 4 passed` },
          { id: t1, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[1].files.join(", ")}\n- Verification: ruff pass; pytest 4 passed` },
          { id: t2, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[2].files.join(", ")}\n- Verification: ruff pass; pytest 12 passed` }
        ],
        ragQuery: `${goal} (${t2})`,
        ragChunks,
        hygieneTokens: 0,
        hygieneCaption: "worker-3 cleared context memory to 0 tokens after completion.",
        worktrees: [`agent/worker-3/${t2} (committed)`],
        testStatus: "PASSED",
        testLog: "$ ruff check . (exit=0)\nAll checks passed!\n\n$ pytest -q (exit=0)\n12 passed in 0.48s"
      },
      {
        short: "8. Audit & Merge",
        title: "Gemini `swarm review` Diff Audit, Merge & Post-Commit Re-Index",
        desc: "External orchestrator audits aggregated git diffs across all 3 worker branches. After human confirmation, Gateway merges to main and incrementally re-indexes Qdrant.",
        activeCubes: ["orchestrator", "rag-gateway", "qdrant", "mind-db"],
        links: [
          { from: "orchestrator", to: "rag-gateway", label: "GET /repo/diffs -> /merge" },
          { from: "rag-gateway", to: "qdrant", label: "SHA-256 Re-Index" },
          { from: "rag-gateway", to: "mind-db", label: "Update indexed_files" }
        ],
        packetTitle: "swarm review -> VERDICT: APPROVE",
        packetProto: "HTTPS + Git post-commit",
        packetPayload: JSON.stringify({
          goal,
          verdict: "VERDICT: APPROVE",
          merged_branches: [
            `agent/worker-1/${t0}`,
            `agent/worker-2/${t1}`,
            `agent/worker-3/${t2}`
          ],
          qdrant_sync: { indexed_files: 6, skipped_unchanged: 14, deleted_files: 0 }
        }, null, 2),
        kvHit: 86,
        dynamicPreview: "All sprint tasks DONE, audited, merged, and incrementally re-indexed.",
        tasks: cloneTasks({
          [t0]: { status: "DONE", worker: "worker-1" },
          [t1]: { status: "DONE", worker: "worker-2" },
          [t2]: { status: "DONE", worker: "worker-3" }
        }),
        locks: [],
        streamDepth: "tasks:ready = 0 (sprint closed)",
        handovers: [
          { id: t0, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[0].files.join(", ")}` },
          { id: t1, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[1].files.join(", ")}` },
          { id: t2, status: "PASSED", body: `- Changed Files: ${cfg.baseTasks[2].files.join(", ")}` }
        ],
        ragQuery: "post-commit git diff-tree -> POST /ingest",
        ragChunks,
        hygieneTokens: 0,
        hygieneCaption: "100% context hygiene maintained across all sprint workers.",
        worktrees: ["main <- merged 3 branches cleanly"],
        testStatus: "APPROVED",
        testLog: "VERDICT: APPROVE\nPost-commit hook synced 6 changed files to Qdrant."
      }
    ];
  }

  const SCENARIOS = {
    happy: createScenarioSteps({
      goal: "Add JWT refresh token rotation with audit logging and unit tests",
      summary: "# Project Architecture Summary\n- Stack: FastAPI + Pydantic v2 + Pytest + Ruff\n- Auth: Stateless access tokens + rotated refresh token family IDs.",
      baseTasks: [
        { id: "t1-token-store", title: "Refresh token family store & rotation", status: "TODO", worker: "-", files: ["app/token_store.py", "tests/test_token_store.py"], deps: [] },
        { id: "t2-audit-logger", title: "Structured auth audit logger", status: "TODO", worker: "-", files: ["app/audit_log.py", "tests/test_audit_log.py"], deps: [] },
        { id: "t3-refresh-route", title: "Wire POST /auth/refresh endpoint", status: "TODO", worker: "-", files: ["app/auth_routes.py", "tests/test_auth_routes.py"], deps: ["t1-token-store", "t2-audit-logger"] }
      ],
      isBlockedScenario: false
    }),
    blocked: createScenarioSteps({
      goal: "Harden JWT refresh rotation with strict secret rotation",
      summary: "# Project Architecture Summary\n- Stack: FastAPI + Pytest + Ruff\n- Strict CI gate: ruff check + pytest must pass before complete_task.",
      baseTasks: [
        { id: "t1-token-store", title: "Secret-backed refresh rotation", status: "TODO", worker: "-", files: ["app/auth.py", "tests/test_auth.py"], deps: [] },
        { id: "t2-auth-guard", title: "Token family reuse guard", status: "TODO", worker: "-", files: ["app/auth.py", "app/guard.py"], deps: [] },
        { id: "t3-integration", title: "Integration tests for rotation", status: "TODO", worker: "-", files: ["app/routes.py", "tests/test_routes.py"], deps: ["t1-token-store", "t2-auth-guard"] }
      ],
      isBlockedScenario: true
    }),
    custom: buildCustomScenario("Add rate-limiting middleware with Redis sliding window and unit tests")
  };

  const state = {
    scenarioKey: "happy",
    preset: "prod-64gb",
    stepIndex: 0,
    selectedCube: "orchestrator",
    activeTab: "trace",
    playing: false,
    speedMs: 2600,
    timerId: null
  };

  // DOM References
  const scenarioSelect = document.getElementById("scenario-select");
  const presetToggle = document.getElementById("preset-toggle");
  const customGoalBar = document.getElementById("custom-goal-bar");
  const customGoalInput = document.getElementById("custom-goal-input");
  const btnApplyGoal = document.getElementById("btn-apply-goal");
  const btnPrev = document.getElementById("btn-prev");
  const btnPlay = document.getElementById("btn-play");
  const btnNext = document.getElementById("btn-next");
  const btnReset = document.getElementById("btn-reset");
  const btnSpeed = document.getElementById("btn-speed");
  const stepBadge = document.getElementById("step-badge");
  const stepTitle = document.getElementById("step-title");
  const stepDesc = document.getElementById("step-desc");
  const stepPills = document.getElementById("step-pills");
  const hardwareStats = document.getElementById("hardware-stats");
  const hostModelLabel = document.getElementById("host-model-label");
  const workerScaleCount = document.getElementById("worker-scale-count");
  const workersRow = document.getElementById("workers-row");
  const isoStage = document.getElementById("iso-stage");
  const packetSvg = document.getElementById("packet-svg");

  const inspectorCubeTitle = document.getElementById("inspector-cube-title");
  const inspectorCubeBadge = document.getElementById("inspector-cube-badge");
  const inspectorCubeDesc = document.getElementById("inspector-cube-desc");
  const inspectorCubeConstraints = document.getElementById("inspector-cube-constraints");
  const packetTitle = document.getElementById("packet-title");
  const packetProto = document.getElementById("packet-proto");
  const packetPayload = document.getElementById("packet-payload");

  const kvHitBadge = document.getElementById("kv-hit-badge");
  const kvMeterFill = document.getElementById("kv-meter-fill");
  const prefixStaticCode = document.getElementById("prefix-static-code");
  const prefixSummaryCode = document.getElementById("prefix-summary-code");
  const prefixDynamicCode = document.getElementById("prefix-dynamic-code");

  const mindTasksTbody = document.getElementById("mind-tasks-tbody");
  const redisLocksWrap = document.getElementById("redis-locks-wrap");
  const redisStreamMeta = document.getElementById("redis-stream-meta");
  const handoverList = document.getElementById("handover-list");

  const ragQueryLine = document.getElementById("rag-query-line");
  const ragChunksList = document.getElementById("rag-chunks-list");

  const hygieneTokensBadge = document.getElementById("hygiene-tokens-badge");
  const hygieneMeterFill = document.getElementById("hygiene-meter-fill");
  const hygieneCaption = document.getElementById("hygiene-caption");
  const testStatusBadge = document.getElementById("test-status-badge");
  const worktreeBadges = document.getElementById("worktree-badges");
  const testLogOutput = document.getElementById("test-log-output");

  function currentSteps() {
    return SCENARIOS[state.scenarioKey];
  }

  function workerCount() {
    return state.preset === "dev-light" ? 1 : 4;
  }

  function mapCubeAlias(id) {
    if (state.preset === "dev-light" && /^worker-[234]$/.test(id)) {
      return "worker-1";
    }
    return id;
  }

  function renderWorkers(step) {
    const count = workerCount();
    workerScaleCount.textContent = String(count);
    workersRow.innerHTML = "";

    const activeSet = new Set((step.activeCubes || []).map(mapCubeAlias));
    const blockedSet = new Set((step.blockedCubes || []).map(mapCubeAlias));

    for (let i = 1; i <= count; i++) {
      const id = `worker-${i}`;
      const assignedTask = (step.tasks || []).find((t) => t.worker === id && t.status !== "TODO");
      const branchTag = assignedTask
        ? `agent/${id}/${assignedTask.id}`
        : "idle (context: 0 tok)";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = `cube-${id}`;
      btn.dataset.cube = id;
      btn.className = "cube-node cube-worker";
      if (activeSet.has(id)) btn.classList.add("active");
      if (blockedSet.has(id)) btn.classList.add("blocked");
      if (state.selectedCube === id) btn.classList.add("selected");

      btn.innerHTML = `
        <div class="cube-3d">
          <div class="face top"><span>W-${i}</span></div>
          <div class="face left"><span>MCP</span></div>
          <div class="face right"><span>${assignedTask ? assignedTask.status : "READY"}</span></div>
        </div>
        <div class="cube-label">
          <strong>${id}</strong>
          <small>Zero DB Creds</small>
        </div>
        <span class="worker-branch-tag" title="${branchTag}">${branchTag}</span>
      `;
      btn.addEventListener("click", () => selectCube(id));
      workersRow.appendChild(btn);
    }
  }

  function renderPacketLines(step) {
    packetSvg.innerHTML = "";
    const stageRect = isoStage.getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return;

    const seen = new Set();
    (step.links || []).forEach((link, idx) => {
      const fromId = mapCubeAlias(link.from);
      const toId = mapCubeAlias(link.to);
      if (fromId === toId) return;
      const key = `${fromId}->${toId}`;
      if (seen.has(key)) return;
      seen.add(key);

      const fromEl = document.getElementById(`cube-${fromId}`);
      const toEl = document.getElementById(`cube-${toId}`);
      if (!fromEl || !toEl) return;

      const r1 = fromEl.getBoundingClientRect();
      const r2 = toEl.getBoundingClientRect();
      const x1 = r1.left - stageRect.left + r1.width / 2;
      const y1 = r1.top - stageRect.top + r1.height / 2;
      const x2 = r2.left - stageRect.left + r2.width / 2;
      const y2 = r2.top - stageRect.top + r2.height / 2;

      const cx = (x1 + x2) / 2;
      const cy = Math.min(y1, y2) - 22 - (idx % 2) * 14;

      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`);
      path.setAttribute("class", `packet-line ${link.tone || ""}`);
      packetSvg.appendChild(path);

      if (link.label) {
        const lx = (x1 + 2 * cx + x2) / 4;
        const ly = (y1 + 2 * cy + y2) / 4;
        const labelW = Math.min(200, link.label.length * 6.5 + 14);

        const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        bg.setAttribute("x", String(lx - labelW / 2));
        bg.setAttribute("y", String(ly - 11));
        bg.setAttribute("width", String(labelW));
        bg.setAttribute("height", "18");
        bg.setAttribute("rx", "5");
        bg.setAttribute("class", "packet-label-bg");
        packetSvg.appendChild(bg);

        const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
        txt.setAttribute("x", String(lx));
        txt.setAttribute("y", String(ly + 1));
        txt.setAttribute("text-anchor", "middle");
        txt.setAttribute("class", "packet-label-text");
        txt.textContent = link.label;
        packetSvg.appendChild(txt);
      }
    });
  }

  function renderCubeInspector() {
    const baseKey = state.selectedCube.startsWith("worker-") ? "worker" : state.selectedCube;
    const meta = CUBE_METADATA[baseKey] || CUBE_METADATA.orchestrator;
    inspectorCubeTitle.textContent = `Selected Node: ${state.selectedCube}`;
    inspectorCubeBadge.textContent = meta.badge;
    inspectorCubeDesc.textContent = meta.desc;
    inspectorCubeConstraints.innerHTML = "";
    meta.constraints.forEach((c) => {
      const li = document.createElement("li");
      li.textContent = c;
      inspectorCubeConstraints.appendChild(li);
    });
  }

  function statusBadgeHtml(status) {
    const map = {
      DONE: "badge-good",
      IN_PROGRESS: "badge-info",
      READY: "badge-warn",
      BLOCKED: "badge-danger",
      TODO: ""
    };
    return `<span class="badge ${map[status] || ""}">${status}</span>`;
  }

  function renderAll() {
    const steps = currentSteps();
    const step = steps[state.stepIndex];

    // Hardware preset banner
    if (state.preset === "dev-light") {
      hardwareStats.textContent = "16GB RAM (dev-light) • 1 Worker • Small Quantized Model";
      hostModelLabel.textContent = "qwen2.5-coder:7b + Embed/Rerank 0.6B";
    } else {
      hardwareStats.textContent = "64GB Unified RAM (prod-64gb) • 4 Workers • KV Prefix Cache Active";
      hostModelLabel.textContent = "Qwen4-35B-A3B + Embed/Rerank 0.6B";
    }

    // Step narrative & pills
    stepBadge.textContent = `STEP ${state.stepIndex + 1} / ${steps.length}`;
    stepTitle.textContent = step.title;
    stepDesc.textContent = step.desc;

    stepPills.innerHTML = "";
    steps.forEach((s, idx) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "step-pill";
      if (idx === state.stepIndex) btn.classList.add("active");
      else if (idx < state.stepIndex) btn.classList.add("done");
      btn.innerHTML = `<strong>${s.short}</strong>`;
      btn.addEventListener("click", () => {
        stopPlayback();
        state.stepIndex = idx;
        renderAll();
      });
      li.appendChild(btn);
      stepPills.appendChild(li);
    });

    // Render workers first, then update static cubes active/selected classes
    renderWorkers(step);
    const activeSet = new Set((step.activeCubes || []).map(mapCubeAlias));
    const blockedSet = new Set((step.blockedCubes || []).map(mapCubeAlias));

    document.querySelectorAll(".cube-node[data-cube]").forEach((el) => {
      const id = el.dataset.cube;
      if (id.startsWith("worker-")) return;
      el.classList.toggle("active", activeSet.has(id));
      el.classList.toggle("blocked", blockedSet.has(id));
      el.classList.toggle("selected", state.selectedCube === id);
    });

    // Cube & Packet Trace Tab
    renderCubeInspector();
    packetTitle.textContent = step.packetTitle;
    packetProto.textContent = step.packetProto;
    packetPayload.textContent = step.packetPayload;

    // Prefix-Cache Stack Tab
    kvHitBadge.textContent = step.kvHit > 0 ? `${step.kvHit}% Prefix Reused` : "Orchestrator Turn";
    kvMeterFill.style.width = `${step.kvHit}%`;
    prefixStaticCode.textContent = STATIC_PROMPT_PREVIEW;
    const summaryText = step.tasks && step.tasks[0]
      ? `# Project Architecture Summary (Cached once per sprint)\n- Goal: ${state.scenarioKey === "custom" ? customGoalInput.value : scenarioSelect.options[scenarioSelect.selectedIndex].text}\n- Test Gate: ruff check . && pytest -q`
      : "";
    prefixSummaryCode.textContent = summaryText;
    prefixDynamicCode.textContent = step.dynamicPreview;

    // Shared Mind & Redis Tab
    mindTasksTbody.innerHTML = "";
    (step.tasks || []).forEach((t) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><code>${t.id}</code></td>
        <td>${statusBadgeHtml(t.status)}</td>
        <td>${t.worker}</td>
        <td><code>${t.files.join(", ")}</code></td>
        <td>${t.deps.length ? t.deps.join(", ") : "-"}</td>
      `;
      mindTasksTbody.appendChild(tr);
    });

    redisLocksWrap.innerHTML = "";
    if (!step.locks || step.locks.length === 0) {
      redisLocksWrap.innerHTML = `<span class="muted small-note">No active file locks held.</span>`;
    } else {
      step.locks.forEach((lk) => {
        const span = document.createElement("span");
        span.className = "lock-pill";
        span.textContent = `lock:${lk.path} -> ${lk.owner} (TTL ${lk.ttl}s)`;
        redisLocksWrap.appendChild(span);
      });
    }
    redisStreamMeta.textContent = step.streamDepth;

    handoverList.innerHTML = "";
    if (!step.handovers || step.handovers.length === 0) {
      handoverList.innerHTML = `<span class="muted small-note">No handover notes recorded yet for this step.</span>`;
    } else {
      step.handovers.forEach((h) => {
        const div = document.createElement("div");
        div.className = "handover-item";
        div.innerHTML = `<strong>${h.id}</strong> (${h.status})<pre class="code-block compact">${h.body}</pre>`;
        handoverList.appendChild(div);
      });
    }

    // Hybrid RAG Funnel Tab
    ragQueryLine.textContent = `Active Query: ${step.ragQuery}`;
    ragChunksList.innerHTML = "";
    (step.ragChunks || []).forEach((c, idx) => {
      const div = document.createElement("div");
      div.className = "chunk-item";
      div.innerHTML = `
        <div class="chunk-head">
          <span>#${idx + 1} ${c.file} (${c.lines})</span>
          <span>RRF ${c.rrf} &rarr; Rerank ${c.rerank}</span>
        </div>
        <pre class="code-block compact">${c.text}</pre>
      `;
      ragChunksList.appendChild(div);
    });

    // Worktrees & Context Hygiene Tab
    hygieneTokensBadge.textContent =
      step.hygieneTokens === 0 ? "0 tokens (clean)" : `${step.hygieneTokens} tokens (in-task)`;
    hygieneTokensBadge.className =
      step.hygieneTokens === 0 ? "badge badge-good" : "badge badge-warn";
    hygieneMeterFill.style.width = `${Math.min(100, Math.round((step.hygieneTokens / 6144) * 100))}%`;
    hygieneCaption.textContent = step.hygieneCaption;

    testStatusBadge.textContent = step.testStatus;
    testStatusBadge.className =
      step.testStatus.includes("PASS") || step.testStatus === "APPROVED"
        ? "badge badge-good"
        : step.testStatus.includes("FAIL")
        ? "badge badge-danger"
        : "badge";

    worktreeBadges.innerHTML = "";
    if (!step.worktrees || step.worktrees.length === 0) {
      worktreeBadges.innerHTML = `<span class="muted small-note">No active worktrees.</span>`;
    } else {
      step.worktrees.forEach((w) => {
        const span = document.createElement("span");
        span.className = "worktree-chip";
        span.textContent = w;
        worktreeBadges.appendChild(span);
      });
    }
    testLogOutput.textContent = step.testLog;

    requestAnimationFrame(() => renderPacketLines(step));
  }

  function selectCube(id) {
    state.selectedCube = id;
    renderAll();
  }

  function stopPlayback() {
    state.playing = false;
    btnPlay.innerHTML = "&#9654; Play";
    if (state.timerId !== null) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
  }

  function startPlayback() {
    stopPlayback();
    state.playing = true;
    btnPlay.innerHTML = "&#10074;&#10074; Pause";
    state.timerId = setInterval(() => {
      const steps = currentSteps();
      if (state.stepIndex < steps.length - 1) {
        state.stepIndex += 1;
        renderAll();
      } else {
        stopPlayback();
      }
    }, state.speedMs);
  }

  // Event Bindings
  scenarioSelect.addEventListener("change", () => {
    stopPlayback();
    state.scenarioKey = scenarioSelect.value;
    state.stepIndex = 0;
    customGoalBar.classList.toggle("hidden", state.scenarioKey !== "custom");
    renderAll();
  });

  btnApplyGoal.addEventListener("click", () => {
    stopPlayback();
    SCENARIOS.custom = buildCustomScenario(customGoalInput.value);
    state.scenarioKey = "custom";
    state.stepIndex = 0;
    renderAll();
  });

  presetToggle.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      presetToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.preset = btn.dataset.preset;
      if (state.preset === "dev-light" && /^worker-[234]$/.test(state.selectedCube)) {
        state.selectedCube = "worker-1";
      }
      renderAll();
    });
  });

  btnPrev.addEventListener("click", () => {
    stopPlayback();
    state.stepIndex = Math.max(0, state.stepIndex - 1);
    renderAll();
  });

  btnNext.addEventListener("click", () => {
    stopPlayback();
    state.stepIndex = Math.min(currentSteps().length - 1, state.stepIndex + 1);
    renderAll();
  });

  btnPlay.addEventListener("click", () => {
    if (state.playing) {
      stopPlayback();
    } else {
      if (state.stepIndex >= currentSteps().length - 1) {
        state.stepIndex = 0;
      }
      startPlayback();
    }
  });

  btnReset.addEventListener("click", () => {
    stopPlayback();
    state.stepIndex = 0;
    renderAll();
  });

  btnSpeed.addEventListener("click", () => {
    state.speedMs = state.speedMs === 2600 ? 1300 : 2600;
    btnSpeed.textContent = state.speedMs === 1300 ? "2x" : "1x";
    if (state.playing) {
      startPlayback();
    }
  });

  document.querySelectorAll(".cube-node[data-cube]").forEach((el) => {
    el.addEventListener("click", () => selectCube(el.dataset.cube));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(`tab-${btn.dataset.tab}`);
      if (target) target.classList.add("active");
    });
  });

  window.addEventListener("resize", () => {
    renderPacketLines(currentSteps()[state.stepIndex]);
  });

  renderAll();
})();
