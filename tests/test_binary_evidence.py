
# import pytest

# from agent.tools.validate import detect_yes_no


# @pytest.mark.parametrize(
#     ("context", "expected"),
#     [
#         (
#             "Wi-Fi is available throughout the hotel.",
#             "Yes",
#         ),
#         (
#             "Wi-Fi is not available at this hotel.",
#             "No",
#         ),
#         (
#             "Wi-Fi is available, but parking is not available.",
#             "Yes",
#         ),
#         (
#             "The hotel offers Wi-Fi connectivity.",
#             "Yes",  # Current implementation limitation
#         ),
#         (
#             "Wi-Fi is available in public areas only.",
#             "Yes",  # Availability is restricted
#         ),
#     ],
# )
# def test_binary_evidence(context, expected):
#     chunks = [{"text": context}]
#     result = detect_yes_no(
#         question="Is Wi-Fi available?",
#         chunks=chunks,
#         entities=["wifi"],
#     )

#     assert result == expected


import pytest
from agent.tools.validate import detect_yes_no, classify_entity_availability, extract_availability_evidence


@pytest.mark.parametrize(
    ("context", "entity", "expected"),
    [
        pytest.param(
            "Wi-Fi is available throughout the hotel.",
            "wifi",
            "Yes",
            id="wifi-available",
        ),
        pytest.param(
            "Wi-Fi is not available at this hotel.",
            "wifi",
            "No",
            id="wifi-unavailable",
        ),
        pytest.param(
            "Wi-Fi is available, but parking is not available.",
            "wifi",
            "Yes",
            id="wifi-positive-parking-negative",
        ),
        pytest.param(
            "The hotel offers Wi-Fi connectivity.",
            "wifi",
            "Yes",
            id="wifi-connectivity",
        ),
        pytest.param(
            "Wi-Fi is available in public areas only.",
            "wifi",
            "Yes",
            id="wifi-restricted",
        ),
        pytest.param(
            "Wi-Fi is not available in guest rooms, "
            "but it is available in the lobby.",
            "wifi",
            "Yes",
            id="wifi-mixed-availability",
        ),
        pytest.param(
            "Wi-Fi is available, but it is not available "
            "in guest rooms.",
            "wifi",
            "Yes",
            id="wifi-restricted-by-room",
        ),
        pytest.param(
            "Wi-Fi is mentioned in the welcome guide.",
            "wifi",
            None,
            id="wifi-mentioned-without-availability",
        ),
        pytest.param(
            "The hotel has no information about parking.",
            "wifi",
            None,
            id="wifi-no-evidence",
        ),
        
        pytest.param(
            "Wi-Fi is disabled throughout the hotel.",
            "wifi",
            "No",
            id="wifi-disabled",
        ),
        pytest.param(
            "Complimentary Wi-Fi is provided throughout the hotel.",
            "wifi",
            "Yes",
            id="wifi-complimentary",
        ),
        pytest.param(
            "Wi-Fi is unavailable except in the lobby.",
            "wifi",
            "Yes",
            id="wifi-exception",
        ),
        pytest.param(
            "The hotel offers parking but does not provide Wi-Fi.",
            "wifi",
            "No",
            id="wifi-not-offered-parking-is",
        ),
        pytest.param(
            "Wi-Fi is available only to registered guests.",
            "wifi",
            "Yes",
            id="wifi-guest-restriction",
        ),
        
        pytest.param(
            "Laundry service is available to hotel guests.",
            "laundry",
            "Yes",
            id="laundry-available",
        ),
        pytest.param(
            "Laundry service is not available at this hotel.",
            "laundry",
            "No",
            id="laundry-unavailable",
        ),
        pytest.param(
            "The swimming pool is closed for maintenance.",
            "swimming pool",
            "No",
            id="pool-closed",
        ),
        pytest.param(
            "The swimming pool is available to hotel guests.",
            "swimming pool",
            "Yes",
            id="pool-available",
        ),


    ],
)
def test_binary_evidence(context, entity, expected):
    chunks = [{"text": context}]

    result = detect_yes_no(
        question=f"Is {entity} available?",
        chunks=chunks,
        entities=[entity],
    )

    assert result == expected

def test_airport_pickup_available_on_request():
    context = "Airport pickup and drop (on request)"

    result = classify_entity_availability(
        "airport_pickup",
        context,
    )

    assert result == "Yes"



# def test_airport_pickup_condition_is_preserved():
#     chunks = [
#         {
#             "text": "Airport pickup and drop (on request)",
#             "used": True,
#         }
#     ]

#     condition = extract_availability_condition(
#         "airport_pickup",
#         chunks,
#     )

#     assert condition == "on request"



def test_airport_pickup_evidence_is_preserved():
    chunks = [
        {
            "text": "Airport pickup and drop (on request)",
            "used": True,
        }
    ]

    evidence = extract_availability_evidence(
        "airport_pickup",
        chunks,
    )

    assert evidence == "Airport pickup and drop (on request)"



def test_room_service_hours_are_preserved():
    chunks = [
        {
            "text": "Room service available from 6:00 AM - 11:00 PM",
            "used": True,
        }
    ]

    evidence = extract_availability_evidence(
        "room_service",
        chunks,
    )

    assert evidence == (
        "Room service available from 6:00 AM - 11:00 PM"
    )


def test_swimming_pool_explicitly_closed():
    context = "swimming pool is closed."

    result = classify_entity_availability(
        "swimming pool",
        context,
    )

    assert result == "No"



def test_swimming_pool_unavailable_returns_no():
    context = "The indoor swimming pool is closed."

    result = classify_entity_availability(
        "swimming pool",
        context,
    )

    assert result == "No"


def test_swimming_pool_without_evidence_returns_none():
    context = "The hotel has a conference room and a coffee shop."

    result = classify_entity_availability(
        "swimming pool",
        context,
    )

    assert result is None



def test_swimming_pool_conflicting_evidence():
    context = (
        "The indoor swimming pool is available. "
        "However, the indoor swimming pool is closed."
    )

    result = classify_entity_availability(
        "swimming pool",
        context,
    )

    assert result is None
