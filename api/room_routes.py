
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import NoReturn

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from agent.rooms import (
    RoomCreate,
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
)
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from fastapi import Request



from api.dependencies import get_authenticated_actor



# --------------------------------------------------
# ROOM STATUS UPDATE REQUEST SCHEMAS
# --------------------------------------------------

class RoomOccupancyStatusUpdateRequest(BaseModel):
    """Request to update a Room's occupancy status."""

    model_config = ConfigDict(extra="forbid")

    occupancy_status: OccupancyStatus


class RoomHousekeepingStatusUpdateRequest(BaseModel):
    """Request to update a Room's housekeeping status."""

    model_config = ConfigDict(extra="forbid")

    housekeeping_status: HousekeepingStatus


class RoomAvailabilityStatusUpdateRequest(BaseModel):
    """Request to update a Room's availability status."""

    model_config = ConfigDict(extra="forbid")

    availability_status: RoomAvailabilityStatus

    out_of_order_reason: str | None = Field(
        default=None,
        max_length=500,
    )

    @field_validator("out_of_order_reason")
    @classmethod
    def normalize_reason(cls, value):
        if value is None:
            return None

        value = value.strip()

        return value or None





router = APIRouter(
    prefix="/{business_id}/{client_id}/rooms",
    tags=["Rooms"],
)

def get_room_service(request: Request):
    return request.app.state.room_service





# --------------------------------------------------
# ROOM DOMAIN ERROR TRANSLATION
# --------------------------------------------------

_ROOM_ERROR_STATUS = {
    # Not found
    "Room not found within this tenant":
        status.HTTP_404_NOT_FOUND,

    "Room does not exist in repository":
        status.HTTP_404_NOT_FOUND,

    # Conflicts
    "Room record has changed since it was retrieved":
        status.HTTP_409_CONFLICT,

    "Room identity and tenant ownership cannot be changed":
        status.HTTP_409_CONFLICT,

    # Invalid domain input
    "Invalid occupancy status":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Invalid housekeeping status":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Invalid room availability status":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Out-of-order reason must be a string":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Out-of-order reason cannot exceed 500 characters":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Out-of-order rooms require a reason":
        status.HTTP_422_UNPROCESSABLE_ENTITY,

    "Out-of-order reason is only valid for out-of-order rooms":
        status.HTTP_422_UNPROCESSABLE_ENTITY,
}


def _raise_room_value_error(error: ValueError) -> NoReturn:
    """Translate known Room domain errors into HTTP errors."""

    message = str(error)
    http_status = _ROOM_ERROR_STATUS.get(message)

    if http_status is None:
        raise error

    raise HTTPException(
        status_code=http_status,
        detail=message,
    ) from error


def _raise_room_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# --------------------------------------------------
# CREATE ROOM
# --------------------------------------------------

@router.post(
    "",
    response_model=RoomRecord,
    status_code=status.HTTP_201_CREATED,
)
def create_room(
    data: RoomCreate,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        return room_service.create_room(
            data=data,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

    except AuthorizationError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to create rooms in this tenant.",
        )


    except ValueError as exc:
        print("\n===== ROOM CREATION VALUE ERROR =====")
        print("Actual error:", repr(exc))
        print("=====================================\n")

        message = str(exc)

        if message == "Room number already exists for this client":
            raise HTTPException(
                status_code=409,
                detail="A room with this number already exists."
            )

        if message == "Cannot assign a room to an inactive location":
            raise HTTPException(
                status_code=400,
                detail="Cannot assign a room to an inactive location."
            )

        raise HTTPException(
            status_code=400,
            detail="Invalid room creation request."
        )

    # except ValueError as exc:
    #     message = str(exc)

    #     if message == "Room number already exists for this client":
    #         raise HTTPException(
    #             status_code=status.HTTP_409_CONFLICT,
    #             detail="A room with this number already exists.",
    #         )

    #     if message == "Cannot assign a room to an inactive location":
    #         raise HTTPException(
    #             status_code=status.HTTP_400_BAD_REQUEST,
    #             detail="Cannot assign a room to an inactive location.",
    #         )

    #     # Do not expose unexpected internal exception messages.
    #     raise HTTPException(
    #         status_code=status.HTTP_400_BAD_REQUEST,
    #         detail="Invalid room creation request.",
    #     )


# --------------------------------------------------
# LIST ROOMS
# --------------------------------------------------

@router.get(
    "",
    response_model=list[RoomRecord],
    status_code=status.HTTP_200_OK,
)
def list_rooms(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        return room_service.list_rooms(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

    except AuthorizationError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to view rooms in this tenant.",
        )


# --------------------------------------------------
# GET ROOM BY NUMBER
# --------------------------------------------------

@router.get(
    "/by-number/{room_number}",
    response_model=RoomRecord,
    status_code=status.HTTP_200_OK,
)
def get_room_by_number(
    room_number: str,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        room = room_service.get_room_by_number(
            room_number=room_number,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

        if room is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Room not found.",
            )

        return room

    except AuthorizationError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to view rooms in this tenant.",
        )


# --------------------------------------------------
# GET ROOM BY ID
# --------------------------------------------------

@router.get(
    "/{room_id}",
    response_model=RoomRecord,
    status_code=status.HTTP_200_OK,
)
def get_room_by_id(
    room_id: UUID,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        room = room_service.get_room_by_id(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

        if room is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Room not found.",
            )

        return room

    except AuthorizationError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to view this room.",
        )







# --------------------------------------------------
# UPDATE ROOM OCCUPANCY STATUS
# --------------------------------------------------

@router.patch(
    "/{room_id}/occupancy",
    response_model=RoomRecord,
    status_code=status.HTTP_200_OK,
)
def update_room_occupancy_status(
    room_id: UUID,
    data: RoomOccupancyStatusUpdateRequest,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        return room_service.update_occupancy_status(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            occupancy_status=data.occupancy_status,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_room_forbidden()

    except ValueError as exc:
        _raise_room_value_error(exc)





# --------------------------------------------------
# UPDATE ROOM HOUSEKEEPING STATUS
# --------------------------------------------------

@router.patch(
    "/{room_id}/housekeeping",
    response_model=RoomRecord,
    status_code=status.HTTP_200_OK,
)
def update_room_housekeeping_status(
    room_id: UUID,
    data: RoomHousekeepingStatusUpdateRequest,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        return room_service.update_housekeeping_status(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            housekeeping_status=data.housekeeping_status,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_room_forbidden()

    except ValueError as exc:
        _raise_room_value_error(exc)







# --------------------------------------------------
# UPDATE ROOM AVAILABILITY STATUS
# --------------------------------------------------

@router.patch(
    "/{room_id}/availability",
    response_model=RoomRecord,
    status_code=status.HTTP_200_OK,
)
def update_room_availability_status(
    room_id: UUID,
    data: RoomAvailabilityStatusUpdateRequest,
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    room_service=Depends(get_room_service),
):
    try:
        return room_service.update_availability_status(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            availability_status=data.availability_status,
            out_of_order_reason=data.out_of_order_reason,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_room_forbidden()

    except ValueError as exc:
        _raise_room_value_error(exc)
