from pydantic import BaseModel, Field
from app.agent.agent import run_agent
from app.observability.logger import ExecutionLogger
from fastapi import FastAPI, HTTPException, Query
from app.evaluation.evaluator import run_evaluation_case
from app.storage.execution_store import ExecutionStore

app = FastAPI(
    title="Harnessi API",
    description="API for executing tasks with the Harnessi agent.",
    version="0.1.0",
)

# Persistent SQLite store for execution history.
execution_store = ExecutionStore()


class ExecuteRequest(BaseModel):
    task: str = Field(min_length=1)


class ExecuteResponse(BaseModel):
    execution_id: str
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

    execution = ExecuteResponse(
        execution_id=logger.execution_id,
        response=result,
        events=logger.get_events(),
    )

    execution_store.save(execution.model_dump())

    return execution


@app.get("/executions/{execution_id}", response_model=ExecuteResponse)
def get_execution(execution_id: str) -> ExecuteResponse:
    execution = execution_store.get(execution_id)

    if execution is None:
        raise HTTPException(
            status_code=404,
            detail="Execution not found.",
        )

    return ExecuteResponse(**execution)

@app.get("/executions", response_model=list[ExecuteResponse])
def list_executions(
    limit: int = Query(default=20, ge=1, le=100),
) -> list[ExecuteResponse]:
    recent_executions = execution_store.list_recent(limit)

    return [
        ExecuteResponse(**execution)
        for execution in recent_executions
    ]

@app.post("/evaluate")
def evaluate_response(request: EvaluateRequest) -> dict:
    try:
        return run_evaluation_case(
            actual=request.actual,
            evaluation_case=request.evaluation_case,
            events=request.events,
            evidence=request.evidence,
            cited_source_ids=request.cited_source_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.post("/executions/{execution_id}/evaluate")
def evaluate_saved_execution(
    execution_id: str,
    request: EvaluateExecutionRequest,
) -> dict:
    execution = execution_store.get(execution_id)

    if execution is None:
        raise HTTPException(
            status_code=404,
            detail="Execution not found.",
        )

    try:
        return run_evaluation_case(
            actual=execution["response"],
            evaluation_case=request.evaluation_case,
            events=execution["events"],
            evidence=request.evidence,
            cited_source_ids=request.cited_source_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc