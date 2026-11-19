import math
import json

from app.evaluation.evaluator import (
    evaluate_exact_match,
    evaluate_required_keywords,
    combine_evaluations,
    validate_evaluation_case,
    run_evaluation_case,
    evaluate_tool_usage,
    evaluate_evidence_references,
    evaluate_semantic_groundedness,
)

from app.evaluation.llm_judge import extract_claims
from app.evaluation.llm_judge import evaluate_claim
from app.evaluation.llm_judge import evaluate_claims

import pytest

def test_exact_match_passes():
    result = evaluate_exact_match(
        actual="4410",
        expected="4410",
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert len(result["checks"]) == 1
    assert result["failures"] == []


def test_exact_match_fails():
    result = evaluate_exact_match(
        actual="4400",
        expected="4410",
    )

    assert result["passed"] is False
    assert result["score"] == 0.0
    assert len(result["failures"]) == 1


def test_exact_match_ignores_surrounding_whitespace():
    result = evaluate_exact_match(
        actual="  4410  ",
        expected="4410",
    )

    assert result["passed"] is True
    assert result["score"] == 1.0


def test_exact_match_is_case_sensitive():
    result = evaluate_exact_match(
        actual="Lagos",
        expected="lagos",
    )

    assert result["passed"] is False


def test_required_keywords_all_present():
    result = evaluate_required_keywords(
        actual="Context engineering improves relevance for LLMs.",
        required_keywords=["context", "relevance", "LLM"],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["failures"] == []


def test_required_keywords_some_missing():
    result = evaluate_required_keywords(
        actual="Context engineering improves relevance.",
        required_keywords=["context", "relevance", "LLM"],
    )

    assert result["passed"] is False
    assert result["score"] == 2 / 3
    assert len(result["failures"]) == 1
    assert result["failures"][0]["keyword"] == "LLM"


def test_required_keywords_are_case_insensitive():
    result = evaluate_required_keywords(
        actual="CONTEXT engineering improves RELEVANCE.",
        required_keywords=["context", "relevance"],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0


def test_required_keywords_empty_list():
    result = evaluate_required_keywords(
        actual="Any response.",
        required_keywords=[],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["checks"] == []


def test_combine_evaluations_all_pass():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": 0.6,
        },
        {
            "result": evaluate_required_keywords(
                "Context engineering improves LLM relevance.",
                ["context", "LLM"],
            ),
            "weight": 0.4,
        },
    ]

    result = combine_evaluations(evaluations)

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert len(result["checks"]) == 3
    assert result["failures"] == []

def test_combine_evaluations_partial_failure():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": 0.6,
        },
        {
            "result": evaluate_required_keywords(
                "Context engineering improves relevance.",
                ["context", "LLM"],
            ),
            "weight": 0.4,
        },
    ]

    result = combine_evaluations(evaluations)

    assert result["passed"] is False
    assert result["score"] == 0.8
    assert len(result["checks"]) == 3
    assert len(result["failures"]) == 1


def test_combine_evaluations_rejects_empty_input():
    with pytest.raises(ValueError):
        combine_evaluations([])


def test_combine_evaluations_rejects_negative_weight():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": -0.5,
        }
    ]

    with pytest.raises(ValueError, match="cannot be negative"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_zero_total_weight():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": 0,
        }
    ]

    with pytest.raises(ValueError, match="greater than zero"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_invalid_score():
    invalid_result = evaluate_exact_match("4410", "4410")
    invalid_result["score"] = 1.5

    evaluations = [
        {
            "result": invalid_result,
            "weight": 1.0,
        }
    ]

    with pytest.raises(ValueError, match="between 0 and 1"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_nan_weight():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": math.nan,
        }
    ]

    with pytest.raises(ValueError, match="must be finite"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_infinite_weight():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": math.inf,
        }
    ]

    with pytest.raises(ValueError, match="must be finite"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_boolean_weight():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
            "weight": True,
        }
    ]

    with pytest.raises(ValueError, match="must be numeric"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_boolean_score():
    result = evaluate_exact_match("4410", "4410")
    result["score"] = True

    evaluations = [
        {
            "result": result,
            "weight": 1.0,
        }
    ]

    with pytest.raises(ValueError, match="must be numeric"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_missing_fields():
    evaluations = [
        {
            "result": evaluate_exact_match("4410", "4410"),
        }
    ]

    with pytest.raises(ValueError, match="result and weight"):
        combine_evaluations(evaluations)


def test_combine_evaluations_rejects_malformed_result():
    evaluations = [
        {
            "result": {"score": 1.0},
            "weight": 1.0,
        }
    ]

    with pytest.raises(ValueError, match="missing required fields"):
        combine_evaluations(evaluations)

def test_validate_evaluation_case_accepts_valid_configuration():
    evaluation_case = {
        "name": "calculator_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "The answer is 42.",
                "weight": 0.6,
            },
            {
                "type": "required_keywords",
                "keywords": ["42", "answer"],
                "weight": 0.4,
            },
        ],
    }

    result = validate_evaluation_case(evaluation_case)

    assert result == evaluation_case


def test_validate_evaluation_case_rejects_non_dictionary():
    with pytest.raises(ValueError):
        validate_evaluation_case("invalid")


def test_validate_evaluation_case_rejects_empty_name():
    evaluation_case = {
        "name": " ",
        "criteria": [{"type": "exact_match", "expected": "42", "weight": 1}],
    }

    with pytest.raises(ValueError):
        validate_evaluation_case(evaluation_case)


def test_validate_evaluation_case_rejects_empty_criteria():
    evaluation_case = {
        "name": "calculator_test",
        "criteria": [],
    }

    with pytest.raises(ValueError):
        validate_evaluation_case(evaluation_case)


def test_validate_evaluation_case_rejects_unsupported_criterion():
    evaluation_case = {
        "name": "calculator_test",
        "criteria": [{"type": "similarity", "weight": 1}],
    }

    with pytest.raises(ValueError):
        validate_evaluation_case(evaluation_case)


def test_validate_evaluation_case_rejects_zero_total_weight():
    evaluation_case = {
        "name": "calculator_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "42",
                "weight": 0,
            }
        ],
    }

    with pytest.raises(ValueError):
        validate_evaluation_case(evaluation_case)

def test_run_evaluation_case_passes_all_criteria():
    evaluation_case = {
        "name": "calculator_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "The answer is 42.",
                "weight": 0.6,
            },
            {
                "type": "required_keywords",
                "keywords": ["answer", "42"],
                "weight": 0.4,
            },
        ],
    }

    result = run_evaluation_case(
        actual="The answer is 42.",
        evaluation_case=evaluation_case,
    )

    assert result["evaluation_name"] == "calculator_test"
    assert result["passed"] is True
    assert result["score"] == 1.0
    assert len(result["checks"]) == 3
    assert result["failures"] == []


def test_run_evaluation_case_combines_weighted_scores():
    evaluation_case = {
        "name": "weighted_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "42",
                "weight": 0.6,
            },
            {
                "type": "required_keywords",
                "keywords": ["42", "correct"],
                "weight": 0.4,
            },
        ],
    }

    result = run_evaluation_case(
        actual="42",
        evaluation_case=evaluation_case,
    )

    # Exact match: 1.0
    # Keywords: 0.5
    # Weighted score: (1.0 * 0.6) + (0.5 * 0.4) = 0.8
    assert result["score"] == 0.8
    assert result["passed"] is False
    assert len(result["failures"]) == 1


def test_run_evaluation_case_fails_exact_match():
    evaluation_case = {
        "name": "exact_match_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "42",
                "weight": 1.0,
            }
        ],
    }

    result = run_evaluation_case(
        actual="43",
        evaluation_case=evaluation_case,
    )

    assert result["passed"] is False
    assert result["score"] == 0.0
    assert len(result["failures"]) == 1


def test_run_evaluation_case_rejects_invalid_configuration():
    evaluation_case = {
        "name": "invalid_test",
        "criteria": [],
    }

    with pytest.raises(ValueError):
        run_evaluation_case(
            actual="42",
            evaluation_case=evaluation_case,
        )

def test_evaluate_tool_usage_passes_required_tool():
    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        }
    ]

    result = evaluate_tool_usage(
        events,
        required_tools=["calculator"],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0


def test_evaluate_tool_usage_fails_when_required_tool_is_missing():
    result = evaluate_tool_usage(
        events=[],
        required_tools=["calculator"],
    )

    assert result["passed"] is False
    assert result["score"] == 0.0
    assert len(result["failures"]) == 1


def test_evaluate_tool_usage_fails_when_forbidden_tool_is_called():
    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "delete_file"},
        }
    ]

    result = evaluate_tool_usage(
        events,
        forbidden_tools=["delete_file"],
    )

    assert result["passed"] is False
    assert result["score"] == 0.0


def test_evaluate_tool_usage_checks_expected_call_count():
    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        },
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        },
    ]

    result = evaluate_tool_usage(
        events,
        expected_call_counts={"calculator": 2},
    )

    assert result["passed"] is True
    assert result["score"] == 1.0


def test_evaluate_tool_usage_fails_on_incorrect_call_count():
    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        }
    ]

    result = evaluate_tool_usage(
        events,
        expected_call_counts={"calculator": 2},
    )

    assert result["passed"] is False
    assert result["score"] == 0.0


def test_evaluate_tool_usage_ignores_retry_events_when_counting_calls():
    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        },
        {
            "event_type": "tool_retry",
            "details": {"tool_name": "calculator", "attempt": 1},
        },
        {
            "event_type": "tool_retry",
            "details": {"tool_name": "calculator", "attempt": 2},
        },
    ]

    result = evaluate_tool_usage(
        events,
        expected_call_counts={"calculator": 1},
    )

    assert result["passed"] is True
    assert result["checks"][0]["actual_calls"] == 1


def test_evaluate_tool_usage_rejects_empty_requirements():
    with pytest.raises(ValueError):
        evaluate_tool_usage(events=[])

def test_run_evaluation_case_combines_answer_and_tool_usage():
    evaluation_case = {
        "name": "calculator_agent_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "The answer is 42.",
                "weight": 0.7,
            },
            {
                "type": "tool_usage",
                "required_tools": ["calculator"],
                "expected_call_counts": {"calculator": 1},
                "weight": 0.3,
            },
        ],
    }

    events = [
        {
            "event_type": "tool_called",
            "details": {"tool_name": "calculator"},
        }
    ]

    result = run_evaluation_case(
        actual="The answer is 42.",
        evaluation_case=evaluation_case,
        events=events,
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["evaluation_name"] == "calculator_agent_test"
    assert len(result["checks"]) == 3

def test_run_evaluation_case_fails_when_required_tool_is_missing():
    evaluation_case = {
        "name": "calculator_agent_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "The answer is 42.",
                "weight": 0.7,
            },
            {
                "type": "tool_usage",
                "required_tools": ["calculator"],
                "weight": 0.3,
            },
        ],
    }

    result = run_evaluation_case(
        actual="The answer is 42.",
        evaluation_case=evaluation_case,
        events=[],
    )

    assert result["passed"] is False
    assert result["score"] == 0.7
    assert len(result["failures"]) == 1

def test_run_evaluation_case_requires_events_for_tool_usage():
    evaluation_case = {
        "name": "calculator_agent_test",
        "criteria": [
            {
                "type": "tool_usage",
                "required_tools": ["calculator"],
                "weight": 1.0,
            }
        ],
    }

    with pytest.raises(ValueError, match="Execution events are required"):
        run_evaluation_case(
            actual="The answer is 42.",
            evaluation_case=evaluation_case,
        )

def test_validate_evaluation_case_rejects_invalid_tool_usage_configuration():
    evaluation_case = {
        "name": "invalid_tool_test",
        "criteria": [
            {
                "type": "tool_usage",
                "required_tools": ["calculator"],
                "expected_call_counts": {"calculator": -1},
                "weight": 1.0,
            }
        ],
    }

    with pytest.raises(ValueError, match="non-negative integers"):
        validate_evaluation_case(evaluation_case)

def test_evaluate_evidence_references_passes_valid_references():
    evidence = [
        {
            "source_id": "doc-001",
            "content": "Lagos is the commercial centre of Nigeria.",
        },
        {
            "source_id": "doc-002",
            "content": "Abuja is the capital of Nigeria.",
        },
    ]

    result = evaluate_evidence_references(
        evidence=evidence,
        cited_source_ids=["doc-001", "doc-002"],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["failures"] == []


def test_evaluate_evidence_references_detects_missing_references():
    evidence = [
        {
            "source_id": "doc-001",
            "content": "Lagos is the commercial centre of Nigeria.",
        }
    ]

    result = evaluate_evidence_references(
        evidence=evidence,
        cited_source_ids=["doc-001", "doc-003"],
    )

    assert result["passed"] is False
    assert result["score"] == 0.5
    assert len(result["failures"]) == 1
    assert result["failures"][0]["source_id"] == "doc-003"


def test_evaluate_evidence_references_rejects_duplicate_source_ids():
    evidence = [
        {"source_id": "doc-001", "content": "First source."},
        {"source_id": "doc-001", "content": "Second source."},
    ]

    with pytest.raises(ValueError, match="Duplicate evidence source ID"):
        evaluate_evidence_references(
            evidence=evidence,
            cited_source_ids=["doc-001"],
        )


def test_evaluate_evidence_references_rejects_empty_evidence_content():
    evidence = [
        {"source_id": "doc-001", "content": " "}
    ]

    with pytest.raises(ValueError, match="non-empty content"):
        evaluate_evidence_references(
            evidence=evidence,
            cited_source_ids=["doc-001"],
        )


def test_evaluate_evidence_references_rejects_empty_citations():
    evidence = [
        {"source_id": "doc-001", "content": "Some evidence."}
    ]

    with pytest.raises(ValueError, match="At least one cited source ID"):
        evaluate_evidence_references(
            evidence=evidence,
            cited_source_ids=[],
        )


def test_evaluate_evidence_references_rejects_invalid_citation_id():
    evidence = [
        {"source_id": "doc-001", "content": "Some evidence."}
    ]

    with pytest.raises(ValueError, match="non-empty string"):
        evaluate_evidence_references(
            evidence=evidence,
            cited_source_ids=[" "],
        )

def test_run_evaluation_case_passes_valid_evidence_references():
    evaluation_case = {
        "name": "grounded_response_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "Abuja is the capital of Nigeria.",
                "weight": 0.7,
            },
            {
                "type": "evidence_references",
                "weight": 0.3,
            },
        ],
    }

    evidence = [
        {
            "source_id": "doc-001",
            "content": "Abuja is the capital of Nigeria.",
        }
    ]

    result = run_evaluation_case(
        actual="Abuja is the capital of Nigeria.",
        evaluation_case=evaluation_case,
        evidence=evidence,
        cited_source_ids=["doc-001"],
    )

    assert result["passed"] is True
    assert result["score"] == 1.0
    assert len(result["checks"]) == 2


def test_run_evaluation_case_fails_on_missing_evidence_reference():
    evaluation_case = {
        "name": "grounded_response_test",
        "criteria": [
            {
                "type": "exact_match",
                "expected": "Abuja is the capital of Nigeria.",
                "weight": 0.7,
            },
            {
                "type": "evidence_references",
                "weight": 0.3,
            },
        ],
    }

    evidence = [
        {
            "source_id": "doc-001",
            "content": "Abuja is the capital of Nigeria.",
        }
    ]

    result = run_evaluation_case(
        actual="Abuja is the capital of Nigeria.",
        evaluation_case=evaluation_case,
        evidence=evidence,
        cited_source_ids=["doc-002"],
    )

    assert result["passed"] is False
    assert result["score"] == 0.7
    assert len(result["failures"]) == 1


def test_run_evaluation_case_requires_evidence_inputs():
    evaluation_case = {
        "name": "grounded_response_test",
        "criteria": [
            {
                "type": "evidence_references",
                "weight": 1.0,
            }
        ],
    }

    with pytest.raises(
        ValueError,
        match="Evidence and cited source IDs are required",
    ):
        run_evaluation_case(
            actual="Abuja is the capital of Nigeria.",
            evaluation_case=evaluation_case,
        )

def test_validate_evaluation_case_accepts_evidence_references():
    evaluation_case = {
        "name": "grounded_response_test",
        "criteria": [
            {
                "type": "evidence_references",
                "weight": 1.0,
            }
        ],
    }

    result = validate_evaluation_case(evaluation_case)

    assert result == evaluation_case

def test_extract_claims_returns_factual_claims(monkeypatch):
    class MockMessage:
        content = """
        {
            "claims": [
                "Abuja is the capital of Nigeria.",
                "Nigeria is located in West Africa."
            ]
        }
        """

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    claims = extract_claims(
        "Abuja is the capital of Nigeria. Nigeria is located in West Africa."
    )

    assert len(claims) == 2
    assert claims[0] == "Abuja is the capital of Nigeria."
    assert claims[1] == "Nigeria is located in West Africa."


def test_extract_claims_rejects_empty_response():
    with pytest.raises(ValueError, match="non-empty string"):
        extract_claims("")


def test_extract_claims_rejects_invalid_json(monkeypatch):
    class MockMessage:
        content = "This is not valid JSON."

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        extract_claims("Abuja is the capital of Nigeria.")


def test_extract_claims_rejects_invalid_claim_structure(monkeypatch):
    class MockMessage:
        content = '{"claims": "Abuja is the capital of Nigeria."}'

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    with pytest.raises(ValueError, match="list of claims"):
        extract_claims("Abuja is the capital of Nigeria.")

@pytest.mark.parametrize(
    "verdict",
    ["supported", "contradicted", "not_supported"],
)
def test_evaluate_claim_accepts_valid_verdicts(monkeypatch, verdict):
    class MockMessage:
        content = json.dumps({
            "verdict": verdict,
            "relevant_sources": ["doc-001"],
            "reason": "Evaluation explanation.",
        })

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    result = evaluate_claim(
        claim="Abuja is the capital of Nigeria.",
        evidence=[
            {
                "source_id": "doc-001",
                "content": "Abuja is the capital of Nigeria.",
            }
        ],
    )

    assert result["verdict"] == verdict
    assert result["relevant_sources"] == ["doc-001"]
    assert result["claim"] == "Abuja is the capital of Nigeria."


def test_evaluate_claim_rejects_empty_claim():
    with pytest.raises(ValueError, match="non-empty string"):
        evaluate_claim(
            claim=" ",
            evidence=[
                {"source_id": "doc-001", "content": "Some evidence."}
            ],
        )


def test_evaluate_claim_rejects_empty_evidence():
    with pytest.raises(ValueError, match="At least one evidence item"):
        evaluate_claim(
            claim="Abuja is the capital of Nigeria.",
            evidence=[],
        )


def test_evaluate_claim_rejects_invalid_json(monkeypatch):
    class MockMessage:
        content = "Invalid JSON"

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        evaluate_claim(
            claim="Abuja is the capital of Nigeria.",
            evidence=[
                {"source_id": "doc-001", "content": "Some evidence."}
            ],
        )


def test_evaluate_claim_rejects_invalid_verdict(monkeypatch):
    class MockMessage:
        content = json.dumps({
            "verdict": "uncertain",
            "relevant_sources": [],
            "reason": "Unclear evidence.",
        })

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    with pytest.raises(ValueError, match="invalid claim verdict"):
        evaluate_claim(
            claim="Abuja is the capital of Nigeria.",
            evidence=[
                {"source_id": "doc-001", "content": "Some evidence."}
            ],
        )


def test_evaluate_claim_rejects_unknown_source_ids(monkeypatch):
    class MockMessage:
        content = json.dumps({
            "verdict": "supported",
            "relevant_sources": ["doc-999"],
            "reason": "The source supports the claim.",
        })

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    def mock_create(**kwargs):
        return MockResponse()

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        mock_create,
    )

    with pytest.raises(ValueError, match="unknown source IDs"):
        evaluate_claim(
            claim="Abuja is the capital of Nigeria.",
            evidence=[
                {"source_id": "doc-001", "content": "Some evidence."}
            ],
        )


def test_extract_claims_rejects_non_dictionary_json(monkeypatch):
    class MockMessage:
        content = json.dumps(["This is not a claims dictionary."])

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        lambda **kwargs: MockResponse(),
    )

    with pytest.raises(ValueError, match="must return a dictionary"):
        extract_claims("Abuja is the capital of Nigeria.")


def test_evaluate_claim_rejects_non_string_verdict(monkeypatch):
    class MockMessage:
        content = json.dumps({
            "verdict": ["supported"],
            "relevant_sources": ["doc-001"],
            "reason": "Evaluation explanation.",
        })

    class MockChoice:
        message = MockMessage()

    class MockResponse:
        choices = [MockChoice()]

    monkeypatch.setattr(
        "app.evaluation.llm_judge.client.chat.completions.create",
        lambda **kwargs: MockResponse(),
    )

    with pytest.raises(ValueError, match="invalid claim verdict"):
        evaluate_claim(
            claim="Abuja is the capital of Nigeria.",
            evidence=[
                {
                    "source_id": "doc-001",
                    "content": "Abuja is the capital of Nigeria.",
                }
            ],
        )


def test_evaluate_claims_calculates_groundedness_score(monkeypatch):
    verdicts = iter(["supported", "supported", "not_supported"])

    def mock_evaluate_claim(claim, evidence):
        verdict = next(verdicts)
        return {
            "claim": claim,
            "verdict": verdict,
            "relevant_sources": ["doc-001"] if verdict == "supported" else [],
            "reason": "Mock evaluation.",
        }

    monkeypatch.setattr(
        "app.evaluation.llm_judge.evaluate_claim",
        mock_evaluate_claim,
    )

    claims = ["Claim one", "Claim two", "Claim three"]
    evidence = [{"source_id": "doc-001", "content": "Evidence."}]

    result = evaluate_claims(claims, evidence)

    assert result["score"] == 2 / 3
    assert result["passed"] is False
    assert result["total_claims"] == 3
    assert result["supported_claims"] == 2
    assert len(result["results"]) == 3
    assert result["contradicted_claims"] == 0
    assert result["not_supported_claims"] == 1


def test_evaluate_claims_passes_when_all_claims_are_supported(monkeypatch):
    def mock_evaluate_claim(claim, evidence):
        return {
            "claim": claim,
            "verdict": "supported",
            "relevant_sources": ["doc-001"],
            "reason": "Evidence supports the claim.",
        }

    monkeypatch.setattr(
        "app.evaluation.llm_judge.evaluate_claim",
        mock_evaluate_claim,
    )

    result = evaluate_claims(
        claims=["Claim one", "Claim two"],
        evidence=[{"source_id": "doc-001", "content": "Evidence."}],
    )

    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["supported_claims"] == 2
    assert result["contradicted_claims"] == 0
    assert result["not_supported_claims"] == 0


def test_evaluate_claims_rejects_empty_claims():
    with pytest.raises(ValueError, match="At least one claim"):
        evaluate_claims(claims=[], evidence=[{"source_id": "doc-001", "content": "Evidence."}])


def test_evaluate_claims_rejects_invalid_claims():
    with pytest.raises(ValueError, match="Every claim"):
        evaluate_claims(
            claims=["Valid claim", " "],
            evidence=[{"source_id": "doc-001", "content": "Evidence."}],
        )


def test_evaluate_semantic_groundedness(monkeypatch):
    monkeypatch.setattr(
        "app.evaluation.evaluator.extract_claims",
        lambda actual: ["Abuja is the capital of Nigeria.", "Lagos is the capital of Nigeria."],
    )

    monkeypatch.setattr(
        "app.evaluation.evaluator.evaluate_claims",
        lambda claims, evidence: {
            "score": 0.5,
            "passed": False,
            "results": [
                {
                    "claim": claims[0],
                    "verdict": "supported",
                    "relevant_sources": ["doc-001"],
                    "reason": "Evidence confirms the claim.",
                },
                {
                    "claim": claims[1],
                    "verdict": "contradicted",
                    "relevant_sources": ["doc-001"],
                    "reason": "Evidence contradicts the claim.",
                },
            ],
        },
    )

    result = evaluate_semantic_groundedness(
        actual="Abuja is the capital of Nigeria. Lagos is the capital of Nigeria.",
        evidence=[
            {
                "source_id": "doc-001",
                "content": "Abuja is the capital of Nigeria.",
            }
        ],
    )

    assert result["score"] == 0.5
    assert result["passed"] is False
    assert len(result["checks"]) == 2
    assert len(result["failures"]) == 1
    assert result["failures"][0]["verdict"] == "contradicted"


def test_run_evaluation_case_with_semantic_groundedness(monkeypatch):
    monkeypatch.setattr(
        "app.evaluation.evaluator.extract_claims",
        lambda actual: ["Abuja is the capital of Nigeria."],
    )

    monkeypatch.setattr(
        "app.evaluation.evaluator.evaluate_claims",
        lambda claims, evidence: {
            "score": 1.0,
            "passed": True,
            "results": [
                {
                    "claim": claims[0],
                    "verdict": "supported",
                    "relevant_sources": ["doc-001"],
                    "reason": "Evidence confirms the claim.",
                }
            ],
        },
    )

    evaluation_case = {
        "name": "Grounded Response Evaluation",
        "criteria": [
            {
                "type": "semantic_groundedness",
                "weight": 1.0,
            }
        ],
    }

    result = run_evaluation_case(
        actual="Abuja is the capital of Nigeria.",
        evaluation_case=evaluation_case,
        evidence=[
            {
                "source_id": "doc-001",
                "content": "Abuja is the capital of Nigeria.",
            }
        ],
    )

    assert result["evaluation_name"] == "Grounded Response Evaluation"
    assert result["passed"] is True
    assert result["score"] == 1.0
    assert len(result["checks"]) == 1
