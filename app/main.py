from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.agent.agent import run_agent
from app.observability.logger import ExecutionLogger
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(
    title="Harnessi API",
    description="API for executing tasks with the Harnessi agent.",
    version="0.1.0",
)

# Temporary store. Entries disappear when the server restarts.
execution_history: dict[str, dict] = {}


class ExecuteRequest(BaseModel):
    task: str = Field(min_length=1)


class ExecuteResponse(BaseModel):
    execution_id: str
    response: str
    events: list[dict]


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

    execution_history[execution.execution_id] = execution.model_dump()

    return execution


@app.get("/executions/{execution_id}", response_model=ExecuteResponse)
def get_execution(execution_id: str) -> ExecuteResponse:
    execution = execution_history.get(execution_id)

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
    recent_executions = list(execution_history.values())[-limit:]
    recent_executions.reverse()

    return [
        ExecuteResponse(**execution)
        for execution in recent_executions
    ]