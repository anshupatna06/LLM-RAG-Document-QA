
from unittest.mock import patch

import pytest

from agent.tools.validate import validate_answer


@pytest.mark.parametrize(
    ("detector_result", "expected_answer", "expected_grounded"),
    [
        ("Yes", "Yes, wi fi is available.", True),
        ("No", "No, wi fi is not available.", True),
        (None, None, False),
    ],
)
def test_binary_validation(
    detector_result,
    expected_answer,
    expected_grounded,
):
    question = "Is Wi-Fi available?"

    retrieval = {
        "chunks": [
            {
                "text": "Wi-Fi is available throughout the hotel.",
                "used": True,
            }
        ]
    }

    # Mock the detector so this test isolates validate_answer().
    with patch(
        "agent.tools.validate.detect_yes_no",
        return_value=detector_result,
    ):
        answer, result_metrics, meta = validate_answer(
            question,
            retrieval,
            pipeline=None,
            start_time=0,
            system_prompt="",
            memory=None,
            query_type="binary",
            entities=["wifi"],
        )

    if detector_result is None:
        assert answer is not None
        assert result_metrics["grounded"] is False
        assert meta["grounded"] is False
    else:
        assert answer == expected_answer
        assert result_metrics["grounded"] is expected_grounded
        assert meta["grounded"] is expected_grounded



def test_negative_answer_when_facility_is_closed():
    question = "Is the swimming pool available?"
    context = "The indoor swimming pool is closed."

    retrieval = {
        "chunks": [
            {"text": context, "used": True}
        ]
    }

    with patch(
        "agent.tools.validate.detect_yes_no",
        return_value="No",
    ):
        answer, result_metrics, meta = validate_answer(
            question,
            retrieval,
            pipeline=None,
            start_time=0,
            system_prompt="",
            memory=None,
            query_type="binary",
            entities=["swimming pool"],
        )

    print(f"\nClosed-facility response: {answer}")

    assert "closed" in answer.lower()
    assert result_metrics["grounded"] is True
    assert meta["grounded"] is True


def test_negative_answer_preserves_area_restriction():
    question = "Is Wi-Fi available?"
    context = (
        "Wi-Fi is not available in guest rooms, "
        "but it is available in the lobby."
    )

    retrieval = {
        "chunks": [
            {"text": context, "used": True}
        ]
    }

    with patch(
        "agent.tools.validate.detect_yes_no",
        return_value="No",
    ):
        answer, result_metrics, meta = validate_answer(
            question,
            retrieval,
            pipeline=None,
            start_time=0,
            system_prompt="",
            memory=None,
            query_type="binary",
            entities=["wifi"],
        )

    print(f"\nArea-restriction response: {answer}")

    # The answer must preserve the scope of the restriction.
    assert "not available in guest rooms" in answer.lower()
    assert "available in the lobby" in answer.lower()
    assert result_metrics["grounded"] is True
    assert meta["grounded"] is True
