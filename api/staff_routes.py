from typing import NoReturn
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.staff import StaffRecord, StaffRole
from agent.staff_service import StaffService
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class StaffCreateRequest(BaseModel):
    """Fields a client may provide when creating a Staff record."""

    model_config = ConfigDict(extra="forbid")

    full_name: str
    department_id: UUID
    role: StaffRole
    user_id: str | None = None
    email: str | None = None
    phone: str | None = None

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Full name cannot be empty")
        return value

    @field_validator("user_id", mode="before")
    @classmethod
    def validate_user_id(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("user_id must be a string")
        value = value.strip()
        if not value:
            raise ValueError("user_id cannot be empty")
        return value

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Email must be a string")
        value = value.strip().lower()
        return value or None

    @field_validator("phone", mode="before")
    @classmethod
    def normalize_phone(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Phone must be a string")
        value = value.strip()
        return value or None


class StaffUpdateRequest(BaseModel):
    """Partial update payload; omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = None
    department_id: UUID | None = None
    role: StaffRole | None = None
    email: str | None = None
    phone: str | None = None

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Full name cannot be empty")
        return value

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Email must be a string")
        value = value.strip().lower()
        return value or None

    @field_validator("phone", mode="before")
    @classmethod
    def normalize_phone(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Phone must be a string")
        value = value.strip()
        return value or None

    @model_validator(mode="after")
    def validate_patch_fields(self):
        supplied_fields = self.model_fields_set

        if not supplied_fields:
            raise ValueError("At least one Staff field must be provided")

        for field_name in ("full_name", "department_id", "role"):
            if field_name in supplied_fields and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")

        return self


class StaffResponse(BaseModel):
    success: bool = True
    staff: StaffRecord


class StaffListResponse(BaseModel):
    success: bool = True
    count: int
    staff: list[StaffRecord]


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

def get_staff_service(request: Request) -> StaffService:
    return request.app.state.staff_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_STAFF_ERROR_STATUS = {
    "Staff record does not exist": status.HTTP_404_NOT_FOUND,
    "Department not found": status.HTTP_404_NOT_FOUND,
    "User does not exist": status.HTTP_404_NOT_FOUND,
    "Inactive departments cannot receive new tasks": status.HTTP_409_CONFLICT,
    "Cannot associate an inactive User": status.HTTP_409_CONFLICT,
    "User already has an active Staff record in this tenant": status.HTTP_409_CONFLICT,
    "At least one field must be provided": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_staff_value_error(error: ValueError) -> NoReturn:
    """Translate known domain errors without masking unexpected ValueErrors."""

    message = str(error)
    http_status = _STAFF_ERROR_STATUS.get(message)

    # These domain errors contain the conflicting value in their message.
    if http_status is None and message.startswith("Email '") and message.endswith(
        "' is already registered within this tenant"
    ):
        http_status = status.HTTP_409_CONFLICT

    if http_status is None and message.startswith("Staff with ID '") and message.endswith(
        "' already exists"
    ):
        http_status = status.HTTP_409_CONFLICT

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Staff routes
# -----------------------------------------------------------------------------

staff_router = APIRouter(
    prefix="/{business_id}/{client_id}/staff",
    tags=["Staff"],
)


@staff_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=StaffResponse,
)
def create_staff(
    business_id: str,
    client_id: str,
    request_data: StaffCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    # StaffRecord requires a staff_id, but it is an identity field rather than
    # client-controlled input. Generate it at the API boundary.
    try:
        staff = staff_service.create_staff(
            actor_context=actor_context,
            staff_id=str(uuid4()),
            business_id=business_id,
            client_id=client_id,
            full_name=request_data.full_name,
            department_id=request_data.department_id,
            role=request_data.role,
            user_id=request_data.user_id,
            email=request_data.email,
            phone=request_data.phone,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {"success": True, "staff": staff}


@staff_router.get(
    "",
    response_model=StaffListResponse,
)
def list_staff(
    business_id: str,
    client_id: str,
    include_inactive: bool = True,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    try:
        staff_records = staff_service.list_staff(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            include_inactive=include_inactive,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {
        "success": True,
        "count": len(staff_records),
        "staff": staff_records,
    }


@staff_router.get(
    "/by-department/{department_id}",
    response_model=StaffListResponse,
)
def list_department_staff(
    business_id: str,
    client_id: str,
    department_id: UUID,
    include_inactive: bool = True,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    try:
        staff_records = staff_service.list_department_staff(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            include_inactive=include_inactive,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {
        "success": True,
        "count": len(staff_records),
        "staff": staff_records,
    }




@staff_router.get(
    "/my-department",
    response_model=StaffListResponse,
)
def list_my_department_staff(
    business_id: str,
    client_id: str,
    include_inactive: bool = True,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    try:
        staff_records = staff_service.list_my_department_staff(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            include_inactive=include_inactive,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {
        "success": True,
        "count": len(staff_records),
        "staff": staff_records,
    }



@staff_router.patch(
    "/{staff_id}",
    response_model=StaffResponse,
)
def update_staff(
    business_id: str,
    client_id: str,
    staff_id: str,
    request_data: StaffUpdateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    # Preserve PATCH semantics: only explicitly supplied fields are passed to
    # the service. Null is retained for email/phone so either can be cleared.
    update_fields = request_data.model_fields_set
    update_kwargs = {
        field_name: getattr(request_data, field_name)
        for field_name in update_fields
    }

    try:
        staff = staff_service.update_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            **update_kwargs,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {"success": True, "staff": staff}


@staff_router.post(
    "/{staff_id}/deactivate",
    response_model=StaffResponse,
)
def deactivate_staff(
    business_id: str,
    client_id: str,
    staff_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    try:
        staff = staff_service.deactivate_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {"success": True, "staff": staff}


@staff_router.post(
    "/{staff_id}/activate",
    response_model=StaffResponse,
)
def activate_staff(
    business_id: str,
    client_id: str,
    staff_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    staff_service: StaffService = Depends(get_staff_service),
):
    try:
        staff = staff_service.activate_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_staff_value_error(exc)

    return {"success": True, "staff": staff}
