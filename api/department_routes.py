from typing import NoReturn
from uuid import UUID
import re

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.departments import DepartmentRecord
from agent.departments import DepartmentService
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class DepartmentCreateRequest(BaseModel):
    """Fields the client is allowed to provide when creating a Department."""

    model_config = ConfigDict(extra="forbid")

    name: str
    code: str
    description: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be empty")
        return value

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        value = value.strip().upper()
        if not value:
            raise ValueError("Department code cannot be empty")
        if not re.fullmatch(r"[A-Z0-9_]+", value):
            raise ValueError(
                "Department code can contain only letters, numbers and underscores"
            )
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Description cannot be empty when provided")
        return value


class DepartmentUpdateRequest(BaseModel):
    """Partial update payload; omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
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
            raise ValueError("At least one Department field must be provided")

        if "name" in supplied_fields and self.name is None:
            raise ValueError("Name cannot be null")

        return self


class DepartmentResponse(BaseModel):
    success: bool = True
    department: DepartmentRecord


class DepartmentListResponse(BaseModel):
    success: bool = True
    count: int
    departments: list[DepartmentRecord]


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

def get_department_service(request: Request) -> DepartmentService:
    return request.app.state.department_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_DEPARTMENT_ERROR_STATUS = {
    "Department not found": status.HTTP_404_NOT_FOUND,
    "Department does not exist in repository": status.HTTP_404_NOT_FOUND,
    "Department code already exists for this tenant": status.HTTP_409_CONFLICT,
    "Duplicate department ID": status.HTTP_409_CONFLICT,
    "Department identity and tenant ownership cannot be changed": status.HTTP_409_CONFLICT,
    "Department code cannot be changed": status.HTTP_409_CONFLICT,
    "No department changes were provided": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_department_value_error(error: ValueError) -> NoReturn:
    """Translate known domain errors without masking unexpected ValueErrors."""

    message = str(error)
    http_status = _DEPARTMENT_ERROR_STATUS.get(message)

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Department routes
# -----------------------------------------------------------------------------

department_router = APIRouter(
    prefix="/{business_id}/{client_id}/departments",
    tags=["Departments"],
)


@department_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=DepartmentResponse,
)
def create_department(
    business_id: str,
    client_id: str,
    request_data: DepartmentCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    try:
        department = department_service.create_department(
            name=request_data.name,
            code=request_data.code,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            description=request_data.description,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {"success": True, "department": department}


@department_router.get(
    "",
    response_model=DepartmentListResponse,
)
def list_departments(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    try:
        departments = department_service.list_departments(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {
        "success": True,
        "count": len(departments),
        "departments": departments,
    }


@department_router.get(
    "/{department_id}",
    response_model=DepartmentResponse,
)
def get_department(
    business_id: str,
    client_id: str,
    department_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    try:
        department = department_service.get_department(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {"success": True, "department": department}


@department_router.patch(
    "/{department_id}",
    response_model=DepartmentResponse,
)
def update_department(
    business_id: str,
    client_id: str,
    department_id: UUID,
    request_data: DepartmentUpdateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    # Pass only supplied fields. Explicit null for description is meaningful:
    # it tells the service to clear the existing description.
    update_fields = request_data.model_fields_set
    update_kwargs = {}

    if "name" in update_fields:
        update_kwargs["name"] = request_data.name

    if "description" in update_fields:
        update_kwargs["description"] = request_data.description

    try:
        department = department_service.update_department(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            **update_kwargs,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {"success": True, "department": department}


@department_router.post(
    "/{department_id}/deactivate",
    response_model=DepartmentResponse,
)
def deactivate_department(
    business_id: str,
    client_id: str,
    department_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    try:
        department = department_service.deactivate_department(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {"success": True, "department": department}


@department_router.post(
    "/{department_id}/activate",
    response_model=DepartmentResponse,
)
def activate_department(
    business_id: str,
    client_id: str,
    department_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    department_service: DepartmentService = Depends(get_department_service),
):
    try:
        department = department_service.activate_department(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_department_value_error(exc)

    return {"success": True, "department": department}
