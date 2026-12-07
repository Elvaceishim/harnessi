const state = {
  executions: [],
  selectedExecution: null,
  evalMode: "saved",
  runTimerId: null,
};

const TASK_PRESETS = {
  calc: "Use the calculator tool to compute 245 * 18 and state the final number.",
  fail: "Call the calculator tool with the exact expression 245 ** 18 and report the result or error.",
  direct: "Reply with exactly: Harnessi live console check",
};

const EVAL_PRESETS = {
  exact_keywords: {
    case: {
      name: "exact_and_keywords_check",
      criteria: [
        { type: "exact_match", expected: "4410", weight: 0.5 },
        { type: "required_keywords", keywords: ["4410"], weight: 0.5 },
      ],
    },
    actual: "4410",
    evidence: "",
    cited: "",
  },
  tool_usage: {
    case: {
      name: "tool_usage_check",
      criteria: [
        { type: "required_keywords", keywords: ["4410"], weight: 0.5 },
        {
          type: "tool_usage",
          required_tools: ["calculator"],
          expected_call_counts: { calculator: 1 },
          weight: 0.5,
        },
      ],
    },
    actual: "",
    evidence: "",
    cited: "",
  },
  evidence: {
    case: {
      name: "evidence_reference_check",
      criteria: [{ type: "evidence_references", weight: 1.0 }],
    },
    actual: "Abuja is the capital of Nigeria.",
    evidence: JSON.stringify(
      [{ source_id: "doc-001", content: "Abuja is the capital of Nigeria." }],
      null,
      2
    ),
    cited: JSON.stringify(["doc-001"]),
  },
  groundedness: {
    case: {
      name: "semantic_groundedness_check",
      criteria: [
        { type: "evidence_references", weight: 0.3 },
        { type: "semantic_groundedness", weight: 0.7 },
      ],
    },
    actual: "Abuja is the capital of Nigeria. Lagos is the capital of Nigeria.",
    evidence: JSON.stringify(
      [{ source_id: "doc-001", content: "Abuja is the capital of Nigeria." }],
      null,
      2
    ),
    cited: JSON.stringify(["doc-001"]),
  },
};

const elements = {
  historyCountBadge: document.getElementById("history-count-badge"),
  refreshHistoryBtn: document.getElementById("refresh-history-btn"),
  historyLimitSelect: document.getElementById("history-limit-select"),
  historyFilterInput: document.getElementById("history-filter-input"),
  historyError: document.getElementById("history-error"),
  historyList: document.getElementById("history-list"),
  executeForm: document.getElementById("execute-form"),
  taskInput: document.getElementById("task-input"),
  runAgentBtn: document.getElementById("run-agent-btn"),
  runTimer: document.getElementById("run-timer"),
  runnerError: document.getElementById("runner-error"),
  inspectorEmpty: document.getElementById("inspector-empty"),
  inspectorContent: document.getElementById("inspector-content"),
  inspectorBadges: document.getElementById("inspector-badges"),
  inspectedId: document.getElementById("inspected-id"),
  copyIdBtn: document.getElementById("copy-id-btn"),
  useInEvalBtn: document.getElementById("use-in-eval-btn"),
  inspectedTask: document.getElementById("inspected-task"),
  inspectedResponse: document.getElementById("inspected-response"),
  timelineCount: document.getElementById("timeline-count"),
  eventTimeline: document.getElementById("event-timeline"),
  modeSavedBtn: document.getElementById("mode-saved-btn"),
  modeCustomBtn: document.getElementById("mode-custom-btn"),
  savedTargetBanner: document.getElementById("saved-target-banner"),
  evalTargetId: document.getElementById("eval-target-id"),
  customActualGroup: document.getElementById("custom-actual-group"),
  evalActualInput: document.getElementById("eval-actual-input"),
  evalCaseInput: document.getElementById("eval-case-input"),
  evalEvidenceInput: document.getElementById("eval-evidence-input"),
  evalCitedInput: document.getElementById("eval-cited-input"),
  evalEndpointHint: document.getElementById("eval-endpoint-hint"),
  evaluateForm: document.getElementById("evaluate-form"),
  runEvalBtn: document.getElementById("run-eval-btn"),
  evalError: document.getElementById("eval-error"),
  evalResults: document.getElementById("eval-results"),
  evalVerdictBadge: document.getElementById("eval-verdict-badge"),
  evalResultName: document.getElementById("eval-result-name"),
  evalScoreText: document.getElementById("eval-score-text"),
  evalScoreBar: document.getElementById("eval-score-bar"),
  evalChecksList: document.getElementById("eval-checks-list"),
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function summarizeExecution(execution) {
  const events = Array.isArray(execution.events) ? execution.events : [];
  const lastEvent = events[events.length - 1];
  const toolCalls = events.filter((event) => event.event_type === "tool_called").length;

  let status = "unknown";
  if (lastEvent?.event_type === "execution_completed") {
    status = "completed";
  } else if (lastEvent?.event_type === "execution_failed") {
    status = "failed";
  }

  let durationSeconds = lastEvent?.details?.duration_seconds;
  if (typeof durationSeconds !== "number" && events.length >= 2) {
    const startMs = Date.parse(events[0].timestamp);
    const endMs = Date.parse(lastEvent.timestamp);
    if (!Number.isNaN(startMs) && !Number.isNaN(endMs)) {
      durationSeconds = Math.max(0, (endMs - startMs) / 1000);
    }
  }

  return { status, toolCalls, durationSeconds };
}

function formatDuration(seconds) {
  if (typeof seconds !== "number" || Number.isNaN(seconds)) {
    return "—";
  }
  if (seconds < 1) {
    return `${Math.round(seconds * 1000)}ms`;
  }
  return `${seconds.toFixed(2)}s`;
}

function formatDelta(prevTimestamp, currTimestamp) {
  const prevMs = Date.parse(prevTimestamp);
  const currMs = Date.parse(currTimestamp);
  if (Number.isNaN(prevMs) || Number.isNaN(currMs)) {
    return null;
  }
  const deltaSec = Math.max(0, (currMs - prevMs) / 1000);
  return `+${formatDuration(deltaSec)}`;
}

function eventTone(eventType) {
  if (eventType === "execution_completed" || eventType === "tool_succeeded") {
    return { tone: "success", pill: "pill-success" };
  }
  if (
    eventType === "execution_failed" ||
    eventType === "tool_failed" ||
    eventType === "tool_approval_rejected"
  ) {
    return { tone: "error", pill: "pill-error" };
  }
  if (eventType === "tool_retry") {
    return { tone: "warn", pill: "pill-warn" };
  }
  if (eventType === "tool_called" || eventType === "execution_started") {
    return { tone: "info", pill: "pill-info" };
  }
  return { tone: "muted", pill: "pill-muted" };
}

function showAlert(element, message) {
  if (!message) {
    element.textContent = "";
    element.classList.add("hidden");
    return;
  }
  element.textContent = message;
  element.classList.remove("hidden");
}

function renderHistory() {
  const query = elements.historyFilterInput.value.trim().toLowerCase();
  const filtered = state.executions.filter((execution) => {
    if (!query) {
      return true;
    }
    const haystack = [
      execution.execution_id,
      execution.task || "",
      execution.response || "",
    ]
      .join(" ")
      .toLowerCase();
    return haystack.includes(query);
  });

  elements.historyCountBadge.textContent = `${state.executions.length} runs loaded`;

  if (filtered.length === 0) {
    elements.historyList.innerHTML =
      '<div class="empty-state">No matching executions found.</div>';
    return;
  }

  elements.historyList.innerHTML = filtered
    .map((execution) => {
      const { status, toolCalls, durationSeconds } = summarizeExecution(execution);
      const isSelected =
        state.selectedExecution?.execution_id === execution.execution_id;
      const taskLabel = execution.task
        ? escapeHtml(execution.task)
        : "Untitled / legacy run";
      const taskClass = execution.task ? "history-task" : "history-task legacy";

      return `
        <button
          type="button"
          class="history-item ${isSelected ? "active" : ""}"
          data-execution-id="${escapeHtml(execution.execution_id)}"
        >
          <div class="history-item-top">
            <span class="${taskClass}">${taskLabel}</span>
            <span class="status-dot ${status}" title="${escapeHtml(status)}"></span>
          </div>
          <div class="history-item-meta">
            <span class="mono">${escapeHtml(execution.execution_id.slice(0, 8))}</span>
            <span>${toolCalls} tool${toolCalls === 1 ? "" : "s"} · ${formatDuration(durationSeconds)}</span>
          </div>
        </button>
      `;
    })
    .join("");

  elements.historyList.querySelectorAll(".history-item").forEach((button) => {
    button.addEventListener("click", () => {
      loadExecutionById(button.dataset.executionId);
    });
  });
}

function renderInspector(execution) {
  state.selectedExecution = execution;
  renderHistory();

  if (!execution) {
    elements.inspectorEmpty.classList.remove("hidden");
    elements.inspectorContent.classList.add("hidden");
    elements.inspectorBadges.classList.add("hidden");
    elements.evalTargetId.textContent = "None selected";
    return;
  }

  const events = Array.isArray(execution.events) ? execution.events : [];
  const { status, toolCalls, durationSeconds } = summarizeExecution(execution);

  const statusPillClass =
    status === "completed"
      ? "pill-success"
      : status === "failed"
        ? "pill-error"
        : "pill-warn";

  elements.inspectorBadges.innerHTML = `
    <span class="pill ${statusPillClass}">${escapeHtml(status)}</span>
    <span class="pill pill-muted">${toolCalls} tool call${toolCalls === 1 ? "" : "s"}</span>
    <span class="pill pill-muted mono">${formatDuration(durationSeconds)}</span>
  `;
  elements.inspectorBadges.classList.remove("hidden");

  elements.inspectedId.textContent = execution.execution_id;
  elements.inspectedTask.textContent =
    execution.task || "(Task text not recorded for this legacy execution)";
  elements.inspectedResponse.textContent =
    execution.response || "(Empty response)";

  elements.timelineCount.textContent = `${events.length} event${events.length === 1 ? "" : "s"}`;

  if (events.length === 0) {
    elements.eventTimeline.innerHTML =
      '<li class="empty-state">No events recorded for this execution.</li>';
  } else {
    elements.eventTimeline.innerHTML = events
      .map((event, index) => {
        const { tone, pill } = eventTone(event.event_type);
        const delta =
          index > 0
            ? formatDelta(events[index - 1].timestamp, event.timestamp)
            : null;
        const detailsJson = JSON.stringify(event.details || {}, null, 2);

        return `
          <li class="timeline-item tone-${tone}">
            <div class="timeline-top">
              <span class="pill ${pill}">${escapeHtml(event.event_type)}</span>
              <div class="timeline-meta mono">
                ${delta ? `<span>${escapeHtml(delta)}</span>` : ""}
                <span>${escapeHtml(event.timestamp || "no timestamp")}</span>
              </div>
            </div>
            <pre class="timeline-details mono">${escapeHtml(detailsJson)}</pre>
          </li>
        `;
      })
      .join("");
  }

  elements.inspectorEmpty.classList.add("hidden");
  elements.inspectorContent.classList.remove("hidden");
  elements.evalTargetId.textContent = execution.execution_id;
}

async function loadHistory({ selectLatest = false } = {}) {
  showAlert(elements.historyError, "");
  const limit = elements.historyLimitSelect.value;

  try {
    const response = await fetch(`/executions?limit=${encodeURIComponent(limit)}`);
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Failed to load execution history.");
    }

    state.executions = payload;
    renderHistory();

    if (selectLatest && payload.length > 0) {
      renderInspector(payload[0]);
    }
  } catch (error) {
    showAlert(elements.historyError, error.message);
  }
}

async function loadExecutionById(executionId) {
  try {
    const response = await fetch(`/executions/${encodeURIComponent(executionId)}`);
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Failed to load execution.");
    }
    renderInspector(payload);
  } catch (error) {
    showAlert(elements.historyError, error.message);
  }
}

function startTimer() {
  const startedAt = performance.now();
  elements.runTimer.textContent = "0.0s";
  elements.runTimer.classList.remove("hidden");
  state.runTimerId = window.setInterval(() => {
    const elapsed = (performance.now() - startedAt) / 1000;
    elements.runTimer.textContent = `${elapsed.toFixed(1)}s`;
  }, 100);
}

function stopTimer() {
  if (state.runTimerId !== null) {
    window.clearInterval(state.runTimerId);
    state.runTimerId = null;
  }
  elements.runTimer.classList.add("hidden");
}

async function handleExecuteSubmit(event) {
  event.preventDefault();
  const task = elements.taskInput.value.trim();
  if (!task) {
    showAlert(elements.runnerError, "Please enter a non-empty task.");
    return;
  }

  showAlert(elements.runnerError, "");
  elements.runAgentBtn.disabled = true;
  elements.runAgentBtn.textContent = "Running...";
  startTimer();

  try {
    const response = await fetch("/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task }),
    });
    const payload = await response.json();

    if (!response.ok) {
      const detail = payload.detail || "Execution failed.";
      const idMatch = detail.match(/Inspect execution '([^']+)'/);
      await loadHistory();
      if (idMatch?.[1]) {
        await loadExecutionById(idMatch[1]);
      }
      throw new Error(detail);
    }

    await loadHistory();
    renderInspector(payload);
  } catch (error) {
    showAlert(elements.runnerError, error.message);
  } finally {
    stopTimer();
    elements.runAgentBtn.disabled = false;
    elements.runAgentBtn.textContent = "Run Agent";
  }
}

function setEvalMode(mode) {
  state.evalMode = mode;
  const isSaved = mode === "saved";
  elements.modeSavedBtn.classList.toggle("active", isSaved);
  elements.modeCustomBtn.classList.toggle("active", !isSaved);
  elements.savedTargetBanner.classList.toggle("hidden", !isSaved);
  elements.customActualGroup.classList.toggle("hidden", isSaved);
  elements.evalEndpointHint.innerHTML = isSaved
    ? 'Dispatches <code class="mono">POST /executions/{id}/evaluate</code>'
    : 'Dispatches <code class="mono">POST /evaluate</code>';
}

function applyEvalPreset(key) {
  const preset = EVAL_PRESETS[key];
  if (!preset) {
    return;
  }
  elements.evalCaseInput.value = JSON.stringify(preset.case, null, 2);
  elements.evalEvidenceInput.value = preset.evidence;
  elements.evalCitedInput.value = preset.cited;
  if (preset.actual) {
    elements.evalActualInput.value = preset.actual;
  }
}

function parseOptionalJson(text, fieldName) {
  const trimmed = text.trim();
  if (!trimmed) {
    return null;
  }
  try {
    return JSON.parse(trimmed);
  } catch {
    throw new Error(`${fieldName} must contain valid JSON.`);
  }
}

function renderEvaluationResult(result) {
  const pct = Math.round((result.score ?? 0) * 100);
  elements.evalVerdictBadge.textContent = result.passed ? "PASSED" : "FAILED";
  elements.evalVerdictBadge.className = `pill ${
    result.passed ? "pill-success" : "pill-error"
  }`;
  elements.evalResultName.textContent = result.evaluation_name;
  elements.evalScoreText.textContent = `${pct}% (${Number(result.score).toFixed(2)})`;
  elements.evalScoreBar.style.width = `${pct}%`;
  elements.evalScoreBar.classList.toggle("fail", !result.passed);

  const checks = Array.isArray(result.checks) ? result.checks : [];
  if (checks.length === 0) {
    elements.evalChecksList.innerHTML =
      '<div class="empty-state">No individual checks reported.</div>';
  } else {
    elements.evalChecksList.innerHTML = checks
      .map((check) => {
        const badgeClass = check.passed ? "pill-success" : "pill-error";
        const badgeLabel = check.passed ? "PASS" : "FAIL";
        const summaryFields = { ...check };
        delete summaryFields.name;
        delete summaryFields.passed;

        return `
          <div class="check-card">
            <div class="check-card-top">
              <strong class="mono">${escapeHtml(check.name || "check")}</strong>
              <span class="pill ${badgeClass}">${badgeLabel}</span>
            </div>
            <div class="check-detail mono">${escapeHtml(
              JSON.stringify(summaryFields, null, 2)
            )}</div>
          </div>
        `;
      })
      .join("");
  }

  elements.evalResults.classList.remove("hidden");
}

async function handleEvaluateSubmit(event) {
  event.preventDefault();
  showAlert(elements.evalError, "");

  try {
    const evaluationCase = parseOptionalJson(
      elements.evalCaseInput.value,
      "Evaluation case"
    );
    if (!evaluationCase) {
      throw new Error("Evaluation case JSON is required.");
    }

    const evidence = parseOptionalJson(elements.evalEvidenceInput.value, "Evidence");
    const citedSourceIds = parseOptionalJson(
      elements.evalCitedInput.value,
      "Cited source IDs"
    );

    let url = "/evaluate";
    const body = { evaluation_case: evaluationCase };

    if (state.evalMode === "saved") {
      if (!state.selectedExecution) {
        throw new Error("Select an execution from history first, or switch to Custom Response.");
      }
      url = `/executions/${encodeURIComponent(state.selectedExecution.execution_id)}/evaluate`;
    } else {
      body.actual = elements.evalActualInput.value;
    }

    if (evidence !== null) {
      body.evidence = evidence;
    }
    if (citedSourceIds !== null) {
      body.cited_source_ids = citedSourceIds;
    }

    elements.runEvalBtn.disabled = true;
    elements.runEvalBtn.textContent = "Evaluating...";

    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Evaluation failed.");
    }

    renderEvaluationResult(payload);
  } catch (error) {
    showAlert(elements.evalError, error.message);
  } finally {
    elements.runEvalBtn.disabled = false;
    elements.runEvalBtn.textContent = "Run Evaluation";
  }
}

function wireEvents() {
  elements.refreshHistoryBtn.addEventListener("click", () => loadHistory());
  elements.historyLimitSelect.addEventListener("change", () => loadHistory());
  elements.historyFilterInput.addEventListener("input", renderHistory);
  elements.executeForm.addEventListener("submit", handleExecuteSubmit);
  elements.evaluateForm.addEventListener("submit", handleEvaluateSubmit);

  elements.copyIdBtn.addEventListener("click", async () => {
    if (!state.selectedExecution) {
      return;
    }
    try {
      await navigator.clipboard.writeText(state.selectedExecution.execution_id);
      elements.copyIdBtn.textContent = "Copied";
      window.setTimeout(() => {
        elements.copyIdBtn.textContent = "Copy";
      }, 1200);
    } catch {
      elements.copyIdBtn.textContent = "Copy";
    }
  });

  elements.useInEvalBtn.addEventListener("click", () => {
    setEvalMode("saved");
    document
      .getElementById("evaluation-workbench")
      .scrollIntoView({ behavior: "smooth" });
  });

  document.querySelectorAll("[data-task-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      const preset = TASK_PRESETS[button.dataset.taskPreset];
      if (preset) {
        elements.taskInput.value = preset;
        elements.taskInput.focus();
      }
    });
  });

  document.querySelectorAll("[data-eval-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      setEvalMode(button.dataset.evalMode);
    });
  });

  document.querySelectorAll("[data-eval-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      applyEvalPreset(button.dataset.evalPreset);
    });
  });
}

applyEvalPreset("tool_usage");
setEvalMode("saved");
wireEvents();
loadHistory({ selectLatest: true });
