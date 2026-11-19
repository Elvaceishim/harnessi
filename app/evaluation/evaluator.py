
import math

from typing import Any

from app.evaluation.llm_judge import extract_claims, evaluate_claims

def evaluate_exact_match(
    actual: str,
    expected: str,
) -> dict[str, Any]:
    """Check whether an agent's response matches an expected answer."""

    passed = actual.strip() == expected.strip()

    check = {
        "name": "exact_match",
        "passed": passed,
        "expected": expected,
        "actual": actual,
    }

    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "checks": [check],
        "failures": [] if passed else [check],
    }


def evaluate_required_keywords(
    actual: str,
    required_keywords: list[str],
) -> dict[str, Any]:
    """Check whether a response contains all required keywords."""

    normalized_actual = actual.casefold()

    checks = []

    for keyword in required_keywords:
        passed = keyword.casefold() in normalized_actual

        checks.append({
            "name": "required_keyword",
            "keyword": keyword,
            "passed": passed,
        })

    passed_count = sum(
        1 for check in checks if check["passed"]
    )

    total_checks = len(checks)

    score = (
        passed_count / total_checks
        if total_checks > 0
        else 1.0
    )

    failures = [
        check for check in checks
        if not check["passed"]
    ]

    return {
        "passed": len(failures) == 0,
        "score": score,
        "checks": checks,
        "failures": failures,
    }

def combine_evaluations(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Combine evaluation results using weighted scoring."""

    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("At least one evaluation is required.")

    total_weight = 0.0
    weighted_score = 0.0

    checks = []
    failures = []

    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise ValueError("Each evaluation must be a dictionary.")

        if "result" not in evaluation or "weight" not in evaluation:
            raise ValueError(
                "Each evaluation must contain a result and weight."
            )

        result = evaluation["result"]
        weight = evaluation["weight"]

        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            raise ValueError("Evaluation weights must be numeric.")

        if not math.isfinite(weight):
            raise ValueError("Evaluation weights must be finite.")

        if weight < 0:
            raise ValueError("Evaluation weights cannot be negative.")

        if not isinstance(result, dict):
            raise ValueError("Evaluation result must be a dictionary.")

        required_fields = {"passed", "score", "checks", "failures"}

        if not required_fields.issubset(result):
            raise ValueError("Evaluation result is missing required fields.")

        if not isinstance(result["passed"], bool):
            raise ValueError("Evaluation passed status must be boolean.")

        score = result["score"]

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
        ):
            raise ValueError("Evaluation score must be numeric.")

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Evaluation scores must be finite and between 0 and 1.")

        if not isinstance(result["checks"], list):
            raise ValueError("Evaluation checks must be a list.")

        if not isinstance(result["failures"], list):
            raise ValueError("Evaluation failures must be a list.")

        total_weight += weight
        weighted_score += score * weight

        checks.extend(result["checks"])
        failures.extend(result["failures"])

    if not math.isfinite(total_weight):
        raise ValueError("Total evaluation weight must be finite.")

    if total_weight == 0:
        raise ValueError("Total evaluation weight must be greater than zero.")

    score = weighted_score / total_weight

    return {
        "passed": all(
            evaluation["result"]["passed"]
            for evaluation in evaluations
        ),
        "score": score,
        "checks": checks,
        "failures": failures,
    }

def validate_evaluation_case(
    evaluation_case: dict[str, Any],
) -> dict[str, Any]:
    """Validate an evaluation case configuration."""

    if not isinstance(evaluation_case, dict):
        raise ValueError("Evaluation case must be a dictionary.")

    name = evaluation_case.get("name")
    criteria = evaluation_case.get("criteria")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Evaluation case requires a non-empty name.")

    if not isinstance(criteria, list) or not criteria:
        raise ValueError("Evaluation case requires at least one criterion.")

    total_weight = 0.0

    for criterion in criteria:
        if not isinstance(criterion, dict):
            raise ValueError("Each criterion must be a dictionary.")

        criterion_type = criterion.get("type")
        weight = criterion.get("weight")

        supported_types = {
            "exact_match",
            "required_keywords",
            "tool_usage",
            "evidence_references",
            "semantic_groundedness",
        }

        if (
            not isinstance(criterion_type, str)
            or criterion_type not in supported_types
        ):
            raise ValueError(
                f"Unsupported evaluation criterion: '{criterion_type}'."
            )

        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
        ):
            raise ValueError("Criterion weight must be numeric.")

        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "Criterion weight must be finite and non-negative."
            )

        if criterion_type == "exact_match":
            expected = criterion.get("expected")

            if not isinstance(expected, str) or not expected.strip():
                raise ValueError(
                    "Exact-match criteria require a non-empty expected answer."
                )

        elif criterion_type == "required_keywords":
            keywords = criterion.get("keywords")

            if not isinstance(keywords, list) or not keywords:
                raise ValueError(
                    "Keyword criteria require at least one keyword."
                )

            if any(
                not isinstance(keyword, str) or not keyword.strip()
                for keyword in keywords
            ):
                raise ValueError(
                    "Every required keyword must be a non-empty string."
                )

        elif criterion_type == "tool_usage":
            required_tools = criterion.get("required_tools", [])
            forbidden_tools = criterion.get("forbidden_tools", [])
            expected_counts = criterion.get("expected_call_counts", {})

            for field_name, tools in [
                ("required_tools", required_tools),
                ("forbidden_tools", forbidden_tools),
            ]:
                if not isinstance(tools, list):
                    raise ValueError(
                        f"{field_name} must be a list."
                    )

                if any(
                    not isinstance(tool, str) or not tool.strip()
                    for tool in tools
                ):
                    raise ValueError(
                        f"Every entry in {field_name} must be a non-empty string."
                    )

            if not isinstance(expected_counts, dict):
                raise ValueError(
                    "Expected call counts must be a dictionary."
                )

            for tool_name, count in expected_counts.items():
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError(
                        "Expected call count tool names must be non-empty strings."
                    )

                if (
                    not isinstance(count, int)
                    or isinstance(count, bool)
                    or count < 0
                ):
                    raise ValueError(
                        "Expected tool call counts must be non-negative integers."
                    )

            if not required_tools and not forbidden_tools and not expected_counts:
                raise ValueError(
                    "Tool-use criteria require at least one requirement."
                )

        total_weight += weight

    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError(
            "Total criterion weight must be finite and greater than zero."
        )

    return evaluation_case

def run_evaluation_case(
    actual: str,
    evaluation_case: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, str]] | None = None,
    cited_source_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run configured evaluation criteria against an agent response."""

    validate_evaluation_case(evaluation_case)

    evaluations = []

    for criterion in evaluation_case["criteria"]:
        criterion_type = criterion["type"]
        weight = criterion["weight"]

        if criterion_type == "exact_match":
            result = evaluate_exact_match(
                actual=actual,
                expected=criterion["expected"],
            )

        elif criterion_type == "required_keywords":
            result = evaluate_required_keywords(
                actual=actual,
                required_keywords=criterion["keywords"],
            )

        elif criterion_type == "tool_usage":
            if events is None:
                raise ValueError(
                    "Execution events are required for tool-use evaluation."
                )

            result = evaluate_tool_usage(
                events=events,
                required_tools=criterion.get("required_tools"),
                forbidden_tools=criterion.get("forbidden_tools"),
                expected_call_counts=criterion.get("expected_call_counts"),
            )

        elif criterion_type == "evidence_references":
            if evidence is None or cited_source_ids is None:
                raise ValueError(
                    "Evidence and cited source IDs are required "
                    "for evidence-reference evaluation."
                )

            result = evaluate_evidence_references(
                evidence=evidence,
                cited_source_ids=cited_source_ids,
            )

        elif criterion_type == "semantic_groundedness":
            if evidence is None:
                raise ValueError(
                    "Evidence is required for semantic-groundedness evaluation."
                )

            result = evaluate_semantic_groundedness(
                actual=actual,
                evidence=evidence,
            )

        evaluations.append({
            "result": result,
            "weight": weight,
        })

    combined_result = combine_evaluations(evaluations)

    return {
        "evaluation_name": evaluation_case["name"],
        **combined_result,
    }

def evaluate_tool_usage(
    events: list[dict[str, Any]],
    required_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
    expected_call_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate whether an agent used tools according to requirements."""

    required_tools = required_tools or []
    forbidden_tools = forbidden_tools or []
    expected_call_counts = expected_call_counts or {}

    tool_calls = {}

    for event in events:
        if event.get("event_type") != "tool_called":
            continue

        details = event.get("details", {})
        tool_name = details.get("tool_name")

        if isinstance(tool_name, str):
            tool_calls[tool_name] = tool_calls.get(tool_name, 0) + 1

    checks = []

    for tool_name in required_tools:
        call_count = tool_calls.get(tool_name, 0)

        checks.append({
            "name": "required_tool",
            "tool_name": tool_name,
            "passed": call_count > 0,
            "actual_calls": call_count,
        })

    for tool_name in forbidden_tools:
        call_count = tool_calls.get(tool_name, 0)

        checks.append({
            "name": "forbidden_tool",
            "tool_name": tool_name,
            "passed": call_count == 0,
            "actual_calls": call_count,
        })

    for tool_name, expected_count in expected_call_counts.items():
        actual_count = tool_calls.get(tool_name, 0)

        checks.append({
            "name": "expected_call_count",
            "tool_name": tool_name,
            "expected_calls": expected_count,
            "actual_calls": actual_count,
            "passed": actual_count == expected_count,
        })

    if not checks:
        raise ValueError("At least one tool-use requirement is required.")

    passed_count = sum(
        1 for check in checks if check["passed"]
    )

    failures = [
        check for check in checks
        if not check["passed"]
    ]

    return {
        "passed": len(failures) == 0,
        "score": passed_count / len(checks),
        "checks": checks,
        "failures": failures,
    }

def evaluate_evidence_references(
    evidence: list[dict[str, str]],
    cited_source_ids: list[str],
) -> dict[str, Any]:
    """Check whether cited source IDs exist in the supplied evidence."""

    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list.")

    if not isinstance(cited_source_ids, list) or not cited_source_ids:
        raise ValueError("At least one cited source ID is required.")

    available_source_ids = set()

    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Each evidence item must be a dictionary.")

        source_id = item.get("source_id")
        content = item.get("content")

        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Every evidence item requires a valid source ID.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Every evidence item requires non-empty content.")

        if source_id in available_source_ids:
            raise ValueError(f"Duplicate evidence source ID: '{source_id}'.")

        available_source_ids.add(source_id)

    if any(
        not isinstance(source_id, str) or not source_id.strip()
        for source_id in cited_source_ids
    ):
        raise ValueError("Every cited source ID must be a non-empty string.")

    checks = []

    for source_id in cited_source_ids:
        passed = source_id in available_source_ids

        checks.append({
            "name": "evidence_reference",
            "source_id": source_id,
            "passed": passed,
        })

    failures = [
        check for check in checks
        if not check["passed"]
    ]

    passed_count = len(checks) - len(failures)

    return {
        "passed": len(failures) == 0,
        "score": passed_count / len(checks),
        "checks": checks,
        "failures": failures,
    }


def evaluate_semantic_groundedness(
    actual: str,
    evidence: list[dict[str, str]],
) -> dict[str, Any]:
    """Evaluate whether factual claims in a response are grounded in evidence."""

    claims = extract_claims(actual)

    evaluation = evaluate_claims(
        claims=claims,
        evidence=evidence,
    )

    checks = [
        {
            "name": "semantic_groundedness",
            "claim": result["claim"],
            "verdict": result["verdict"],
            "relevant_sources": result["relevant_sources"],
            "reason": result["reason"],
            "passed": result["verdict"] == "supported",
        }
        for result in evaluation["results"]
    ]

    failures = [
        check for check in checks
        if not check["passed"]
    ]

    return {
        "passed": evaluation["passed"],
        "score": evaluation["score"],
        "checks": checks,
        "failures": failures,
    }
