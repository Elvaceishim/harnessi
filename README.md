# Harnessi

Harnessi is an infrastructure layer for executing, observing, controlling, persisting, and evaluating AI agents. Instead of bundling agent logic into a single-purpose chatbot, Harnessi separates task execution, structured event logging, context and approval controls, SQLite persistence, and output evaluation into focused components.

## Capabilities

- **Reliable execution (`app/agent/`, `app/harness/`):** Multi-round tool-calling loop (`run_agent`) with a per-task tool-call budget (`MAX_TOOL_CALLS_PER_TASK = 3`), JSON argument validation, error classification (`transient`, `permission`, `validation`, `internal`), bounded retries for retry-safe transient errors, and optional `spawn`-based multiprocessing tool isolation with timeouts.
- **Observability (`app/observability/`):** `ExecutionLogger` records deep-copied, UTC-timestamped events (`execution_started`, `tool_called`, `tool_retry`, `tool_approval_rejected`, `tool_succeeded`, `tool_failed`, `execution_completed`, `execution_failed`) keyed by a UUID `execution_id`.
- **Context and control (`app/context/`, `app/agent/`):** `ContextManager` validates OpenAI-style conversation messages and enforces a heuristic token budget (`max_context_tokens = 8000`, `chars_per_token = 4` by default). `run_agent` also accepts an optional `approval_callback(tool_name, arguments) -> bool` to gate tool execution.
- **Persistence (`app/storage/`):** `ExecutionStore` persists execution records (`execution_id`, `response`, `events`) to SQLite (`data/harnessi.db` by default) in WAL mode so execution history survives server restarts.
- **Evaluation (`app/evaluation/`):** `run_evaluation_case` scores responses using weighted criteria across `exact_match`, `required_keywords`, `tool_usage`, `evidence_references`, and LLM-judged `semantic_groundedness`.
- **Developer API (`app/main.py`):** FastAPI HTTP interface for executing tasks, inspecting saved execution history, and running evaluations.

## Project Structure

```text
harnessi/
├── .env.example
├── .gitignore
├── requirements.txt
├── app/
│   ├── main.py                 # FastAPI app and HTTP endpoints
│   ├── agent/
│   │   ├── agent.py            # run_agent loop, argument validation, execute_tool
│   │   └── llm.py              # OpenRouter client wrapper (OpenAI SDK)
│   ├── context/
│   │   └── manager.py          # ContextManager message validation and token budget
│   ├── evaluation/
│   │   ├── evaluator.py        # Criterion evaluators and weighted case runner
│   │   └── llm_judge.py        # Claim extraction and groundedness judge
│   ├── harness/
│   │   ├── error_handler.py    # Error classification for retry decisions
│   │   ├── retry_handler.py    # Bounded retry execution for transient errors
│   │   └── tool_manager.py     # Tool registry, permissions, and process isolation
│   ├── observability/
│   │   └── logger.py           # ExecutionLogger structured event store
│   ├── storage/
│   │   └── execution_store.py  # SQLite persistence (ExecutionStore)
│   └── tools/
│       ├── calculator.py       # AST-based arithmetic evaluator
│       └── schemas.py          # OpenAI-format tool schema
└── tests/                      # pytest unit and API integration tests
```

## Setup

Requires Python 3.11.

1. Create and activate a virtual environment:

   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables by copying `.env.example` to `.env` and setting your OpenRouter credentials:

   ```bash
   cp .env.example .env
   ```

   `.env.example`:

   ```env
   OPENROUTER_API_KEY=your_api_key_here
   OPENROUTER_MODEL=openrouter/free
   ```

## Running the API

Start the FastAPI development server from the `harnessi/` directory:

```bash
python -m uvicorn app.main:app --reload
```

- Base URL: `http://127.0.0.1:8000`
- Interactive API docs (Swagger UI): `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

## API Endpoints & Examples

### 1. Execute a task (`POST /execute`)

```bash
curl -s -X POST http://127.0.0.1:8000/execute \
  -H "Content-Type: application/json" \
  -d '{"task": "Calculate 245 * 18 using the calculator tool."}'
```

Returns `ExecuteResponse` (`execution_id`, `response`, `events`) and saves the record to SQLite. If `run_agent` fails unexpectedly (for example, an LLM provider connection error), `/execute` persists the recorded failure events with `response: ""` and returns HTTP `500` referencing the `execution_id` so the failure trace remains inspectable.

### 2. Retrieve an execution (`GET /executions/{execution_id}`)

```bash
curl -s http://127.0.0.1:8000/executions/<execution_id>
```

### 3. List recent executions (`GET /executions`)

Supports `limit` (default `20`, minimum `1`, maximum `100`), ordered newest first:

```bash
curl -s "http://127.0.0.1:8000/executions?limit=5"
```

### 4. Evaluate a supplied response (`POST /evaluate`)

Supports `exact_match`, `required_keywords`, `tool_usage`, `evidence_references`, and `semantic_groundedness`:

```bash
curl -s -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "actual": "The answer is 42.",
    "evaluation_case": {
      "name": "basic_check",
      "criteria": [
        {"type": "exact_match", "expected": "The answer is 42.", "weight": 0.6},
        {"type": "required_keywords", "keywords": ["42", "answer"], "weight": 0.4}
      ]
    }
  }'
```

Returns `EvaluationResponse` (`evaluation_name`, `passed`, `score`, `checks`, `failures`).

### 5. Evaluate a saved execution (`POST /executions/{execution_id}/evaluate`)

Loads the saved `response` and `events` from SQLite and passes them to `run_evaluation_case`:

```bash
curl -s -X POST http://127.0.0.1:8000/executions/<execution_id>/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "evaluation_case": {
      "name": "saved_tool_check",
      "criteria": [
        {"type": "required_keywords", "keywords": ["4410"], "weight": 0.5},
        {"type": "tool_usage", "required_tools": ["calculator"], "weight": 0.5}
      ]
    }
  }'
```

Optional fields `evidence` (`[{"source_id": "...", "content": "..."}]`) and `cited_source_ids` (`["..."]`) can also be passed when evaluating `evidence_references` or `semantic_groundedness`.

## Testing

Run the full test suite with the virtual environment's Python:

```bash
python -m pytest
```

API and storage tests use isolated temporary SQLite databases via `tmp_path` and do not modify `data/harnessi.db`. LLM calls are mocked in unit and API tests.

## Current Scope & Limitations

- **Multiprocessing isolation is not a security sandbox:** `ToolManager` can run tools in a spawned child process with a timeout, which provides a reliability and timeout boundary—not OS-level containment against malicious code.
- **Single built-in tool:** The agent currently wires up one tool (`calculator`, using an AST-based arithmetic evaluator).
- **Local persistence scope:** `ExecutionStore` uses local SQLite (`data/harnessi.db`, WAL mode, immutable execution records) intended for single-node development and validation workflows.
- **LLM-dependent groundedness:** `semantic_groundedness` delegates claim extraction and claim verification to OpenRouter via `app/evaluation/llm_judge.py`, so its results depend on the configured model returning valid JSON matching the expected schema.
