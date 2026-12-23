from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.locations import LocationRecord, LocationService, LocationType
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class LocationCreateRequest(BaseModel):
    """Fields the client is allowed to provide when creating a Location."""

    model_config = ConfigDict(extra="forbid")

    name: str
    location_type: LocationType
    parent_location_id: UUID | None = None
    description: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be empty")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Description cannot be empty when provided")
        return value


class LocationUpdateRequest(BaseModel):
    """Partial update payload; omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    location_type: LocationType | None = None
    parent_location_id: UUID | None = None
    description: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Name cannot be empty")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Description cannot be empty when provided")
        return value

    @model_validator(mode="after")
    def validate_patch_fields(self):
        supplied_fields = self.model_fields_set

        if not supplied_fields:
            raise ValueError("At least one Location field must be provided")

        if "name" in supplied_fields and self.name is None:
            raise ValueError("Name cannot be null")

        if "location_type" in supplied_fields and self.location_type is None:
            raise ValueError("Location type cannot be null")

        return self


class LocationResponse(BaseModel):
    success: bool = True
    location: LocationRecord


class LocationListResponse(BaseModel):
    success: bool = True
    count: int
    locations: list[LocationRecord]


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

def get_location_service(request: Request) -> LocationService:
    return request.app.state.location_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_LOCATION_ERROR_STATUS = {
    # A referenced parent is absent from this tenant. Do not reveal whether an
    # identifier belongs to a different tenant.
    "Parent location does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Location does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Location not found.": status.HTTP_404_NOT_FOUND,

    # The requested transition would violate an existing domain relationship.
    "Cannot create a child under an inactive location": status.HTTP_409_CONFLICT,
    "Cannot assign an inactive parent location": status.HTTP_409_CONFLICT,
    "Cannot deactivate location while active child locations exist": status.HTTP_409_CONFLICT,
    "Circular location hierarchy detected": status.HTTP_409_CONFLICT,
    "Existing circular hierarchy detected": status.HTTP_409_CONFLICT,
    "A location cannot be its own parent": status.HTTP_409_CONFLICT,
    "Duplicate location ID": status.HTTP_409_CONFLICT,

    # Invalid tenant path values.
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Valid business_id and client_id are required.": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_location_value_error(error: ValueError) -> NoReturn:
    """Translate known domain errors without masking unexpected ValueErrors."""

    message = str(error)
    http_status = _LOCATION_ERROR_STATUS.get(message)

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Location routes
# -----------------------------------------------------------------------------

location_router = APIRouter(
    prefix="/{business_id}/{client_id}/locations",
    tags=["Locations"],
)


@location_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=LocationResponse,
)
def create_location(
    business_id: str,
    client_id: str,
    request_data: LocationCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    try:
        location = location_service.create_location(
            business_id=business_id,
            client_id=client_id,
            name=request_data.name,
            location_type=request_data.location_type,
            parent_location_id=request_data.parent_location_id,
            description=request_data.description,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {"success": True, "location": location}


@location_router.get(
    "",
    response_model=LocationListResponse,
)
def list_locations(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    try:
        locations = location_service.list_locations(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {
        "success": True,
        "count": len(locations),
        "locations": locations,
    }


@location_router.get(
    "/{location_id}",
    response_model=LocationResponse,
)
def get_location(
    business_id: str,
    client_id: str,
    location_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    try:
        location = location_service.get_location(
            location_id=location_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {"success": True, "location": location}


@location_router.patch(
    "/{location_id}",
    response_model=LocationResponse,
)
def update_location(
    business_id: str,
    client_id: str,
    location_id: UUID,
    request_data: LocationUpdateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    # Only pass fields actually supplied by the client. In particular, an
    # explicit null for parent_location_id or description must be preserved
    # so the service can distinguish clearing a value from omitting it.
    update_fields = request_data.model_fields_set
    update_kwargs = {}

    if "name" in update_fields:
        update_kwargs["name"] = request_data.name

    if "location_type" in update_fields:
        update_kwargs["location_type"] = request_data.location_type

    if "parent_location_id" in update_fields:
        update_kwargs["parent_location_id"] = request_data.parent_location_id

    if "description" in update_fields:
        update_kwargs["description"] = request_data.description

    try:
        location = location_service.update_location(
            location_id=location_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            **update_kwargs,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {"success": True, "location": location}


@location_router.post(
    "/{location_id}/deactivate",
    response_model=LocationResponse,
)
def deactivate_location(
    business_id: str,
    client_id: str,
    location_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    try:
        location = location_service.deactivate_location(
            location_id=location_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {"success": True, "location": location}


@location_router.post(
    "/{location_id}/activate",
    response_model=LocationResponse,
)
def activate_location(
    business_id: str,
    client_id: str,
    location_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    location_service: LocationService = Depends(get_location_service),
):
    try:
        location = location_service.activate_location(
            location_id=location_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_location_value_error(exc)

    return {"success": True, "location": location}
