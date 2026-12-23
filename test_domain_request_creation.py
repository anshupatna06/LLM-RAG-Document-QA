
# from agent.rooms import room_service, RoomCreate
# from agent.service_requests import (
#     service_request_service,
#     service_request_record_repository,
#     ServiceRequestStatus,
#     RequestActorType
# )

# def test_create_domain_request():

#     # Create a room in this test process.
#     room = room_service.create_room(
#         data=RoomCreate(
#             room_number="306",
#             occupancy_status="vacant",
#             housekeeping_status="dirty",
#             availability_status="available"
#         ),
#         business_id="hotel",
#         client_id="taj"
#     )

#     # Create a ServiceRequest for that room.
#     record = service_request_service.create_domain_request(
#         room_number="306",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="taj",
#         quantity=2,
#         unit="pieces",
#         display_text="2 extra towels"
#     )

#     # Verify the domain record.
#     assert record.room_id == room.room_id
#     assert record.business_id == "hotel"
#     assert record.client_id == "taj"

#     assert record.status == ServiceRequestStatus.PENDING

#     assert record.created_by_type == RequestActorType.SYSTEM
#     assert record.created_by_id == "system:development"

#     # Verify actual repository storage.
#     stored = service_request_record_repository.get_by_id(
#         record.request_id,
#         "hotel",
#         "taj"
#     )

#     assert stored == record

#     print("Domain ServiceRequest creation test passed!")
#     print("Request ID:", record.request_id)
#     print("Room ID:", record.room_id)


# def test_invalid_room_does_not_create_record():

#     repository = service_request_record_repository
#     initial_count = len(repository.storage)

#     try:
#         service_request_service.create_domain_request(
#             room_number="999",
#             request_type="extra_towels",
#             business_id="hotel",
#             client_id="taj",
#             quantity=2,
#             unit="pieces",
#             display_text="2 extra towels"
#         )

#         raise AssertionError("Expected ValueError")

#     except ValueError:
#         pass

#     assert len(repository.storage) == initial_count

#     print("Invalid room creation test passed!")


# from agent.service_requests import serialize_service_request

# def test_domain_request_serialization():

#     room = room_service.create_room(
#         data=RoomCreate(
#             room_number="307",
#             occupancy_status="vacant",
#             housekeeping_status="dirty",
#             availability_status="available"
#         ),
#         business_id="hotel",
#         client_id="taj"
#     )

#     record = service_request_service.create_domain_request(
#         room_number="307",
#         request_type="request_water",
#         business_id="hotel",
#         client_id="taj",
#         quantity=1,
#         unit="pieces",
#         display_text="deliver water bottle"
#     )

#     result = serialize_service_request(
#         record,
#         room_service
#     )

#     assert result["request_id"] == str(record.request_id)
#     assert result["room"] == "307"
#     assert result["request"] == "request_water"
#     assert result["business_id"] == "hotel"
#     assert result["client_id"] == "taj"
#     assert result["status"] == "pending"
#     assert result["quantity"] == 1

#     print("Domain request serialization test passed!")


# def test_list_domain_requests():

#     room = room_service.create_room(
#         data=RoomCreate(
#             room_number="308",
#             occupancy_status="vacant",
#             housekeeping_status="dirty",
#             availability_status="available"
#         ),
#         business_id="hotel",
#         client_id="taj"
#     )

#     record = service_request_service.create_domain_request(
#         room_number="308",
#         request_type="request_water",
#         business_id="hotel",
#         client_id="taj",
#         quantity=1,
#         unit="pieces",
#         display_text="deliver water bottle"
#     )

#     results = service_request_service.list_domain_requests(
#         "hotel",
#         "taj"
#     )

#     matching = [
#         item for item in results
#         if item["request_id"] == str(record.request_id)
#     ]

#     assert len(matching) == 1

#     result = matching[0]

#     assert result["room"] == "308"
#     assert result["request"] == "request_water"
#     assert result["status"] == "pending"
#     assert result["display_text"] == "deliver water bottle"

#     print("Domain request listing test passed!")


# if __name__ == "__main__":
#     test_create_domain_request()
#     test_invalid_room_does_not_create_record()
#     test_domain_request_serialization()
#     test_list_domain_requests()