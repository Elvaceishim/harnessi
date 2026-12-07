import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.agent import run_agent
from app.evaluation.evaluator import run_evaluation_case
from app.observability.logger import ExecutionLogger
from app.storage.execution_store import ExecutionStore

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Harnessi API",
    description="API for executing tasks with the Harnessi agent.",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Persistent SQLite store for execution history.
execution_store = ExecutionStore()


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


class ExecuteRequest(BaseModel):
    task: str = Field(min_length=1)


class ExecuteResponse(BaseModel):
    execution_id: str
    task: str | None = None
    response: str
    events: list[dict]

class EvaluateRequest(BaseModel):
    actual: str
    evaluation_case: dict
    events: list[dict] | None = None
    evidence: list[dict[str, str]] | None = None
    cited_source_ids: list[str] | None = None

class EvaluateExecutionRequest(BaseModel):
    evaluation_case: dict
    evidence: list[dict[str, str]] | None = None
    cited_source_ids: list[str] | None = None


class EvaluationResponse(BaseModel):
    evaluation_name: str
    passed: bool
    score: float
    checks: list[dict[str, Any]]
    failures: list[dict[str, Any]]


def _get_saved_execution(execution_id: str) -> dict:
    try:
        execution = execution_store.get(execution_id)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Execution storage unavailable.",
        ) from exc

    if execution is None:
        raise HTTPException(
            status_code=404,
            detail="Execution not found.",
        )

    return execution


@app.post("/execute", response_model=ExecuteResponse)
def execute_task(request: ExecuteRequest) -> ExecuteResponse:
    logger = ExecutionLogger()

    try:
        result = run_agent(
            task=request.task,
            logger=logger,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        failed_execution = ExecuteResponse(
            execution_id=logger.execution_id,
            task=request.task,
            response="",
            events=logger.get_events(),
        )
        try:
            execution_store.save(failed_execution.model_dump())
        except sqlite3.Error:
            pass
        raise HTTPException(
            status_code=500,
            detail=(
                f"Agent execution failed. Inspect execution "
                f"'{logger.execution_id}' for details."
            ),
        ) from exc

    execution = ExecuteResponse(
        execution_id=logger.execution_id,
        task=request.task,
        response=result,
        events=logger.get_events(),
    )

    try:
        execution_store.save(execution.model_dump())
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Execution storage unavailable.",
        ) from exc

    return execution


@app.get("/executions/{execution_id}", response_model=ExecuteResponse)
def get_execution(execution_id: str) -> ExecuteResponse:
    execution = _get_saved_execution(execution_id)
    return ExecuteResponse(**execution)


@app.get("/executions", response_model=list[ExecuteResponse])
def list_executions(
    limit: int = Query(default=20, ge=1, le=100),
) -> list[ExecuteResponse]:
    try:
        recent_executions = execution_store.list_recent(limit)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Execution storage unavailable.",
        ) from exc

    return [
        ExecuteResponse(**execution)
        for execution in recent_executions
    ]


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate_response(request: EvaluateRequest) -> EvaluationResponse:
    try:
        result = run_evaluation_case(
            actual=request.actual,
            evaluation_case=request.evaluation_case,
            events=request.events,
            evidence=request.evidence,
            cited_source_ids=request.cited_source_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Evaluation failed due to an internal error.",
        ) from exc

    return EvaluationResponse(**result)


@app.post(
    "/executions/{execution_id}/evaluate",
    response_model=EvaluationResponse,
)
def evaluate_saved_execution(
    execution_id: str,
    request: EvaluateExecutionRequest,
) -> EvaluationResponse:
    execution = _get_saved_execution(execution_id)

    try:
        result = run_evaluation_case(
            actual=execution["response"],
            evaluation_case=request.evaluation_case,
            events=execution["events"],
            evidence=request.evidence,
            cited_source_ids=request.cited_source_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Evaluation failed due to an internal error.",
        ) from exc

    return EvaluationResponse(**result)