
# from agent.service_requests import (
#     create_service_request,
#     get_all_requests,
#     update_request_status,
# )


# def test_legacy_flow():

#     request = create_service_request(
#         room_number="305",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="gardenia",
#         quantity=2,
#         unit="pieces",
#         display_text="2 extra towels"
#     )

#     request_id = request["request_id"]

#     assert request["status"] == "pending"
#     print("PASS: Existing creation function works")

#     requests = get_all_requests("hotel", "gardenia")

#     assert any(
#         item["request_id"] == request_id
#         for item in requests
#     )
#     print("PASS: Existing retrieval function works")

#     result = update_request_status(
#         request_id,
#         "in_progress",
#         "hotel",
#         "gardenia"
#     )

#     assert result["success"] is True
#     assert result["request"]["status"] == "in_progress"
#     print("PASS: Existing status update works")

#     result = update_request_status(
#         request_id,
#         "completed",
#         "hotel",
#         "another_client"
#     )

#     assert result["success"] is False
#     assert result["reason"] == "request_not_found"
#     print("PASS: Tenant isolation preserved")

#     print("\nAll legacy flow tests completed.")


# if __name__ == "__main__":
#     test_legacy_flow()
