import os

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator


class GuestSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    room_number: str = Field(min_length=1, max_length=30)

    @field_validator("room_number")
    @classmethod
    def normalize_room_number(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Room number is required")
        return value


class GuestSessionCreateResponse(BaseModel):
    success: bool = True
    guest_session_id: str
    guest_session_token: str
    room_number: str


def get_guest_session_service(request: Request):
    return request.app.state.guest_session_service


def get_room_service(request: Request):
    return request.app.state.room_service


guest_session_router = APIRouter(
    prefix="/{business_id}/{client_id}/guest-sessions",
    tags=["Guest Sessions"],
)


@guest_session_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=GuestSessionCreateResponse,
)
def create_manual_guest_session(
    business_id: str,
    client_id: str,
    request_data: GuestSessionCreateRequest,
    guest_session_service=Depends(get_guest_session_service),
    room_service=Depends(get_room_service),
):
    """Development bootstrap: a manually supplied room number is not proof of occupancy."""

    # Fail closed unless this development-only bootstrap was explicitly enabled.
    manual_sessions_enabled = (
        os.getenv("ALLOW_MANUAL_GUEST_SESSIONS", "true").strip().lower()
        in {"1", "true", "yes"}
    )
    if not manual_sessions_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Manual guest-session creation is disabled.",
        )

    # RoomService owns the repository in the current implementation. This is a
    # tenant-scoped existence lookup only; it does not authenticate occupancy.
    room = room_service.repository.get_by_number(
        request_data.room_number,
        business_id,
        client_id,
    )
    if room is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Room does not exist for this client.",
        )

    created = guest_session_service.create_guest_session(
        business_id=business_id,
        client_id=client_id,
        room_id=str(room.room_id),
    )

    return {
        "success": True,
        "guest_session_id": created.guest_session_id,
        "guest_session_token": created.token,
        "room_number": room.room_number,
    }
