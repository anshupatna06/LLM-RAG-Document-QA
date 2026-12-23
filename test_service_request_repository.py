
# from agent.service_requests import InMemoryServiceRequestRepository


# def test_repository():

#     storage = []

#     repository = InMemoryServiceRequestRepository(storage)

#     request = {
#         "request_id": "REQ-1001",
#         "business_id": "hotel",
#         "client_id": "gardenia",
#         "room": "305",
#         "request": "extra_towels",
#         "status": "pending"
#     }

#     # 1. Test insertion
#     repository.add(request)

#     assert len(storage) == 1
#     print("PASS: Request stored")

#     # 2. Test retrieval by ID
#     result = repository.get_by_id(
#         "REQ-1001",
#         "hotel",
#         "gardenia"
#     )

#     assert result is not None
#     assert result["room"] == "305"
#     print("PASS: Request retrieved")

#     # 3. Test tenant isolation
#     result = repository.get_by_id(
#         "REQ-1001",
#         "hotel",
#         "another_hotel"
#     )

#     assert result is None
#     print("PASS: Cross-tenant retrieval rejected")

#     # 4. Test tenant listing
#     results = repository.list_by_tenant(
#         "hotel",
#         "gardenia"
#     )

#     assert len(results) == 1
#     print("PASS: Tenant listing works")

#     # 5. Test updating
#     repository.update(
#         request,
#         {"status": "in_progress"}
#     )

#     assert request["status"] == "in_progress"
#     print("PASS: Repository update works")

#     # 6. Test duplicate ID
#     try:
#         repository.add(request)
#         raise AssertionError("Expected duplicate ID failure")

#     except ValueError:
#         print("PASS: Duplicate request ID rejected")


# if __name__ == "__main__":
#     test_repository()
#     print("\nAll repository tests completed.")
