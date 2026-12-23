# app.py
import os
from contextlib import asynccontextmanager
import asyncio
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from agent import executor
from backend.state import state, DATA_DIR
from backend.schemas import QueryRequest
from rag_core.pipeline import RAGPipeline
from retrieval.similarity import retrieve_top_k
#from llm.llm_model import LLM
from agent.agent_controller import RAGAgent
from agent.executor import AgentExecutor
from business.welcome_message import generate_welcome_message
from business.business_config import get_business_config
from fastapi.middleware.cors import CORSMiddleware
import shutil
from business.router import detect_business
from agent.service_requests import ServiceRequestCreate, LegacyServiceRequestStatusUpdate
from agent.actor_context import ActorContext
from agent.actor_resolution_service import ActorResolutionService
from agent.staff_service import StaffService
from agent.rooms import RoomCreate, room_service
from api.room_routes import router as room_router
from api.location_routes import location_router
from api.work_assignments_routes import work_assignment_router
from agent.rooms import location_service, work_assignment_service, operational_task_service

from business.hotel.explore import HOTEL_EXPLORE
from business.hotel.branches import HOTEL_BRANCHES
from agent.rooms import RoomCreate, room_service
from agent.service_requests import (
    ServiceRequestCreate,
    serialize_service_request,
    ServiceRequestService,
    ServiceRequestStatus
)

from agent.user_repository import InMemoryUserRepository
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.staff_repository import InMemoryStaffRepository
from agent.activity_log_service import ActivityLogService
from agent.locations import InMemoryLocationRepository, LocationType
from agent.departments import InMemoryDepartmentRepository, DepartmentService
from agent.authorization_service import AuthorizationService
from agent.tenant_membership_repository import InMemoryTenantMembershipRepository
from agent.tenant_membership_service import TenantMembershipService
from agent.rooms import InMemoryRoomRepository
from agent.user_service import UserService
from agent.staff_authorization_policy import StaffAuthorizationPolicy
from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.guest_session_repository import InMemoryGuestSessionRepository
from agent.guest_session_service import GuestSessionService
from uuid import UUID
from agent.staff import StaffRole




from agent.rooms import (
    RoomCreate,
    room_service,
    user_service,
    request_service,
    task_schedule_occurrence_service,
    tenant_membership_service,
    session_service,
    actor_resolution_service,
    department_service,
    authentication_service,
    guest_session_service,
    password_hasher,
    task_schedule_runner
)
from agent.tenant_membership import TenantMembershipRole
from agent.session_repository import InMemorySessionRepository
from agent.session_service import SessionService

from agent.security.password_hasher import PasswordHasher
from agent.security.authentication_service import AuthenticationService
from agent.rooms import staff_service, task_schedule_service

from api.auth_routes import router as auth_router
from api.department_routes import department_router
from api.staff_routes import staff_router
from api.operational_task_routes import operational_task_router
from api.task_schedule_routes import task_schedule_router
from api.service_request_routes import service_request_router
from api.task_schedule_occurrence_routes import task_schedule_occurrence_router
from api.guest_session_routes import guest_session_router
from api.room_routes import router




import math
def sanitize_for_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    return obj



from dotenv import load_dotenv

load_dotenv()





def seed_development_user():

    if os.getenv(
        "DEMO_SEED_ENABLED",
        "false",
    ).strip().lower() != "true":
        return

    # --------------------------------------------------
    # 1. READ DEVELOPMENT CONFIGURATION
    # --------------------------------------------------

    user_id = os.getenv("DEV_USER_ID")
    email = os.getenv("DEV_USER_EMAIL")
    password = os.getenv("DEV_USER_PASSWORD")

    business_id = os.getenv("DEV_BUSINESS_ID")
    client_id = os.getenv("DEV_CLIENT_ID")

    membership_id = os.getenv(
        "DEV_MEMBERSHIP_ID",
        "dev-membership-001",
    )

    tenant_role_value = os.getenv(
        "DEV_TENANT_ROLE",
        "manager",
    ).strip().lower()

    # Receptionist configuration.
    # DEV_STAFF_ID and DEV_STAFF_FULL_NAME are retained
    # as fallbacks for compatibility with the old seeder.

    receptionist_id = os.getenv(
        "DEV_RECEPTIONIST_STAFF_ID",
        os.getenv("DEV_STAFF_ID", "dev-staff-001"),
    ).strip()

    receptionist_name = os.getenv(
        "DEV_RECEPTIONIST_FULL_NAME",
        os.getenv("DEV_STAFF_FULL_NAME", "Development Receptionist"),
    ).strip()

    receptionist_email = os.getenv(
        "DEV_RECEPTIONIST_EMAIL",
        os.getenv("DEV_STAFF_EMAIL"),
    )

    receptionist_phone = os.getenv(
        "DEV_RECEPTIONIST_PHONE",
        os.getenv("DEV_STAFF_PHONE"),
    )

    # Housekeeping Supervisor configuration.

    supervisor_id = os.getenv(
        "DEV_HOUSEKEEPING_SUPERVISOR_STAFF_ID",
        "dev-housekeeping-supervisor-001",
    ).strip()

    supervisor_name = os.getenv(
        "DEV_HOUSEKEEPING_SUPERVISOR_FULL_NAME",
        "Development Housekeeping Supervisor",
    ).strip()

    supervisor_email = os.getenv(
        "DEV_HOUSEKEEPING_SUPERVISOR_EMAIL",
    )

    supervisor_phone = os.getenv(
        "DEV_HOUSEKEEPING_SUPERVISOR_PHONE",
    )

    # Housekeeping Attendant configuration.

    attendant_id = os.getenv(
        "DEV_HOUSEKEEPING_ATTENDANT_STAFF_ID",
        "dev-housekeeping-attendant-001",
    ).strip()

    attendant_name = os.getenv(
        "DEV_HOUSEKEEPING_ATTENDANT_FULL_NAME",
        "Development Housekeeping Attendant",
    ).strip()

    attendant_email = os.getenv(
        "DEV_HOUSEKEEPING_ATTENDANT_EMAIL",
    )

    attendant_phone = os.getenv(
        "DEV_HOUSEKEEPING_ATTENDANT_PHONE",
    )

    # Front Office department configuration.
    # Existing DEV_STAFF_DEPARTMENT_* variables remain
    # supported as fallbacks.

    front_office_name = os.getenv(
        "DEV_FRONT_OFFICE_DEPARTMENT_NAME",
        os.getenv("DEV_STAFF_DEPARTMENT_NAME", "Front Office"),
    ).strip()

    front_office_code = os.getenv(
        "DEV_FRONT_OFFICE_DEPARTMENT_CODE",
        os.getenv("DEV_STAFF_DEPARTMENT_CODE", "FRONT_OFFICE"),
    ).strip().upper()

    front_office_description = os.getenv(
        "DEV_FRONT_OFFICE_DEPARTMENT_DESCRIPTION",
        os.getenv(
            "DEV_STAFF_DEPARTMENT_DESCRIPTION",
            "Development department for Front Office operations.",
        ),
    ).strip() or None

    # Housekeeping department configuration.

    housekeeping_name = os.getenv(
        "DEV_HOUSEKEEPING_DEPARTMENT_NAME",
        "Housekeeping",
    ).strip()

    housekeeping_code = os.getenv(
        "DEV_HOUSEKEEPING_DEPARTMENT_CODE",
        "HOUSEKEEPING",
    ).strip().upper()

    housekeeping_description = os.getenv(
        "DEV_HOUSEKEEPING_DEPARTMENT_DESCRIPTION",
        "Development department for housekeeping operations.",
    ).strip() or None

    # --------------------------------------------------
    # 2. VALIDATE AND NORMALIZE CONFIGURATION
    # --------------------------------------------------

    required_values = {
        "DEV_USER_ID": user_id,
        "DEV_USER_EMAIL": email,
        "DEV_USER_PASSWORD": password,
        "DEV_BUSINESS_ID": business_id,
        "DEV_CLIENT_ID": client_id,
        "DEV_MEMBERSHIP_ID": membership_id,
        "DEV_RECEPTIONIST_STAFF_ID": receptionist_id,
        "DEV_RECEPTIONIST_FULL_NAME": receptionist_name,
        "DEV_HOUSEKEEPING_SUPERVISOR_STAFF_ID": supervisor_id,
        "DEV_HOUSEKEEPING_SUPERVISOR_FULL_NAME": supervisor_name,
        "DEV_HOUSEKEEPING_ATTENDANT_STAFF_ID": attendant_id,
        "DEV_HOUSEKEEPING_ATTENDANT_FULL_NAME": attendant_name,
        "DEV_FRONT_OFFICE_DEPARTMENT_NAME": front_office_name,
        "DEV_FRONT_OFFICE_DEPARTMENT_CODE": front_office_code,
        "DEV_HOUSEKEEPING_DEPARTMENT_NAME": housekeeping_name,
        "DEV_HOUSEKEEPING_DEPARTMENT_CODE": housekeeping_code,
    }

    missing_values = [
        name
        for name, value in required_values.items()
        if not isinstance(value, str) or not value.strip()
    ]

    if missing_values:
        raise RuntimeError(
            "Missing development configuration: "
            + ", ".join(missing_values)
        )

    user_id = user_id.strip()
    email = email.strip().lower()
    password = password.strip()
    business_id = business_id.strip()
    client_id = client_id.strip()
    membership_id = membership_id.strip()

    def normalize_optional(value, *, lowercase=False):
        if not value or not value.strip():
            return None

        value = value.strip()
        return value.lower() if lowercase else value

    receptionist_email = normalize_optional(
        receptionist_email,
        lowercase=True,
    )
    receptionist_phone = normalize_optional(receptionist_phone)

    supervisor_email = normalize_optional(
        supervisor_email,
        lowercase=True,
    )
    supervisor_phone = normalize_optional(supervisor_phone)

    attendant_email = normalize_optional(
        attendant_email,
        lowercase=True,
    )
    attendant_phone = normalize_optional(attendant_phone)

    # Staff IDs must be unique.
    staff_ids = [
        receptionist_id,
        supervisor_id,
        attendant_id,
    ]

    if len(set(staff_ids)) != len(staff_ids):
        raise RuntimeError(
            "Each development Staff association must have "
            "a different Staff ID."
        )

    # Department identifiers must be distinct.
    if (
        front_office_code.casefold()
        == housekeeping_code.casefold()
        or front_office_name.casefold()
        == housekeeping_name.casefold()
    ):
        raise RuntimeError(
            "Front Office and Housekeeping must have "
            "different department names and codes."
        )

    # --------------------------------------------------
    # 3. VALIDATE TENANT MEMBERSHIP ROLE
    # --------------------------------------------------

    try:
        tenant_role = TenantMembershipRole(tenant_role_value)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid DEV_TENANT_ROLE: {tenant_role_value}"
        ) from exc

    # These three roles are intentionally fixed.
    # Each association represents a separate demo workspace.

    staff_specs = [
        {
            "staff_id": receptionist_id,
            "full_name": receptionist_name,
            "role": StaffRole.RECEPTIONIST,
            "department_code": front_office_code,
            "email": receptionist_email,
            "phone": receptionist_phone,
        },
        {
            "staff_id": supervisor_id,
            "full_name": supervisor_name,
            "role": StaffRole.HOUSEKEEPING_SUPERVISOR,
            "department_code": housekeeping_code,
            "email": supervisor_email,
            "phone": supervisor_phone,
        },
        {
            "staff_id": attendant_id,
            "full_name": attendant_name,
            "role": StaffRole.HOUSEKEEPING_ATTENDANT,
            "department_code": housekeeping_code,
            "email": attendant_email,
            "phone": attendant_phone,
        },
    ]

    configured_emails = [
        spec["email"]
        for spec in staff_specs
        if spec["email"] is not None
    ]

    if len(configured_emails) != len(set(configured_emails)):
        raise RuntimeError(
            "The configured Staff email addresses must be unique."
        )

    # --------------------------------------------------
    # 4. CREATE OR REUSE USER
    # --------------------------------------------------

    existing_user = user_service.get_user_by_email(email)

    if existing_user is None:
        password_hash = password_hasher.hash_password(password)

        existing_user = user_service.create_user(
            user_id=user_id,
            email=email,
            password_hash=password_hash,
        )

        print("Development user created.")

    elif existing_user.user_id != user_id:
        raise RuntimeError(
            "DEV_USER_ID does not match the existing development user."
        )

    else:
        print("Development user already exists.")

    if not existing_user.is_active:
        raise RuntimeError("Development user is inactive.")

    # --------------------------------------------------
    # 5. CREATE OR REUSE MANAGER TENANT MEMBERSHIP
    # --------------------------------------------------

    existing_membership = (
        tenant_membership_service.get_active_membership(
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
        )
    )

    if existing_membership is None:

        # Do not reuse a previously revoked membership ID.
        # The membership lifecycle retains revoked records.

        membership_with_configured_id = (
            tenant_membership_service.get_membership(
                membership_id=membership_id,
                business_id=business_id,
                client_id=client_id,
            )
        )

        if membership_with_configured_id is not None:
            raise RuntimeError(
                "The configured development membership ID already "
                "exists. A different ID is required because existing "
                "membership records must not be reactivated."
            )

        existing_membership = (
            tenant_membership_service.create_membership(
                membership_id=membership_id,
                user_id=user_id,
                business_id=business_id,
                client_id=client_id,
                role=tenant_role,
            )
        )

        print("Development Manager membership created.")

    elif existing_membership.role != tenant_role:
        raise RuntimeError(
            "Existing development membership has a different role "
            "from DEV_TENANT_ROLE."
        )

    else:
        print("Development Manager membership already exists.")

    # --------------------------------------------------
    # 6. CREATE AND VALIDATE A SESSION
    # --------------------------------------------------

    created_session = session_service.create_session(user_id)

    authenticated_session = session_service.validate_session(
        created_session.token
    )

    # --------------------------------------------------
    # 7. RESOLVE MANAGER ACTOR CONTEXT
    # --------------------------------------------------

    manager_actor = (
        actor_resolution_service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id=business_id,
            client_id=client_id,
        )
    )

    print("Development Manager ActorContext resolved.")

    # --------------------------------------------------
    # 8. CREATE OR REUSE MAIN BUILDING
    # --------------------------------------------------

    existing_locations = location_service.repository.list_by_tenant(
        business_id=business_id,
        client_id=client_id,
    )

    locations_with_main_building_name = [
        location
        for location in existing_locations
        if location.name.casefold() == "main building"
    ]

    if len(locations_with_main_building_name) > 1:
        raise RuntimeError(
            "Multiple locations named Main Building exist. "
            "Resolve the duplicate records before seeding."
        )

    main_building = (
        locations_with_main_building_name[0]
        if locations_with_main_building_name
        else None
    )

    if main_building is None:

        main_building = location_service.create_location(
            business_id=business_id,
            client_id=client_id,
            name="Main Building",
            location_type=LocationType.BUILDING,
            description="Default development building.",
            actor_context=manager_actor,
        )

        print("Development Main Building created.")

    else:

        if main_building.location_type != LocationType.BUILDING:
            raise RuntimeError(
                "A location named Main Building already exists "
                "with a different location type."
            )

        if not main_building.is_active:
            raise RuntimeError(
                "The development Main Building exists but is inactive. "
                "Activate it explicitly before continuing."
            )

        print("Development Main Building already exists.")

    # --------------------------------------------------
    # 9. CREATE OR REUSE DEPARTMENTS
    # --------------------------------------------------

    existing_departments = department_service.repository.list_by_tenant(
        business_id,
        client_id,
    )

    def get_or_create_department(
        *,
        name,
        code,
        description,
    ):
        matching_departments = [
            department
            for department in existing_departments
            if (
                department.name.casefold() == name.casefold()
                or department.code.casefold() == code.casefold()
            )
        ]

        if len(matching_departments) > 1:
            raise RuntimeError(
                f"Multiple departments conflict with the configured "
                f"name or code: {name} / {code}."
            )

        if matching_departments:

            department = matching_departments[0]

            if (
                department.name != name
                or department.code.casefold() != code.casefold()
            ):
                raise RuntimeError(
                    f"An existing department conflicts with the "
                    f"configured department: {name} / {code}."
                )

            if not department.is_active:
                raise RuntimeError(
                    f"The development department '{name}' exists "
                    "but is inactive."
                )

            print(f"Development department already exists: {name}")

            return department

        department = department_service.create_department(
            name=name,
            code=code,
            business_id=business_id,
            client_id=client_id,
            actor_context=manager_actor,
            description=description,
        )

        existing_departments.append(department)

        print(f"Development department created: {name}")

        return department

    front_office_department = get_or_create_department(
        name=front_office_name,
        code=front_office_code,
        description=front_office_description,
    )

    housekeeping_department = get_or_create_department(
        name=housekeeping_name,
        code=housekeeping_code,
        description=housekeeping_description,
    )

    departments_by_code = {
        front_office_code: front_office_department,
        housekeeping_code: housekeeping_department,
    }

    # --------------------------------------------------
    # 10. CREATE OR REUSE ALL THREE STAFF ASSOCIATIONS
    # --------------------------------------------------

    def get_or_create_staff(spec):
        staff_id = spec["staff_id"]
        staff_role = spec["role"]
        department = departments_by_code[spec["department_code"]]

        # Retrieve the exact configured Staff ID.
        existing_staff = staff_service.get_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        if existing_staff is not None:

            expected_values = {
                "user_id": user_id,
                "business_id": business_id,
                "client_id": client_id,
                "full_name": spec["full_name"],
                "department_id": department.department_id,
                "role": staff_role,
            }

            for field, expected_value in expected_values.items():
                actual_value = getattr(existing_staff, field)

                if actual_value != expected_value:
                    raise RuntimeError(
                        f"Existing development Staff record "
                        f"'{staff_id}' has a conflicting {field}."
                    )

            if not existing_staff.is_active:
                raise RuntimeError(
                    f"Development Staff record '{staff_id}' exists "
                    "but is inactive."
                )

            if (
                spec["email"] is not None
                and existing_staff.email != spec["email"]
            ):
                raise RuntimeError(
                    f"Existing Staff record '{staff_id}' has a "
                    "different configured email."
                )

            if (
                spec["phone"] is not None
                and existing_staff.phone != spec["phone"]
            ):
                raise RuntimeError(
                    f"Existing Staff record '{staff_id}' has a "
                    "different configured phone number."
                )

            print(
                f"Development Staff association already exists: "
                f"{existing_staff.full_name} "
                f"({existing_staff.role.value})"
            )

            return existing_staff

        # Do not silently create a second active association
        # for the same User and role using a different Staff ID.

        existing_user_staff = staff_service.list_active_staff_by_user(
            user_id=user_id,
        )

        conflicting_staff = [
            staff
            for staff in existing_user_staff
            if (
                staff.business_id == business_id
                and staff.client_id == client_id
                and staff.role == staff_role
            )
        ]

        if conflicting_staff:
            raise RuntimeError(
                f"An active Staff association for role "
                f"'{staff_role.value}' already exists with a different "
                "Staff ID. Reconcile the existing record or update "
                "the development configuration."
            )

        created_staff = staff_service.create_staff(
            actor_context=manager_actor,
            staff_id=staff_id,
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
            full_name=spec["full_name"],
            department_id=department.department_id,
            role=staff_role,
            email=spec["email"],
            phone=spec["phone"],
        )

        print(
            f"Development Staff association created: "
            f"{created_staff.full_name} "
            f"({created_staff.role.value})"
        )

        return created_staff

    receptionist = get_or_create_staff(staff_specs[0])
    supervisor = get_or_create_staff(staff_specs[1])
    attendant = get_or_create_staff(staff_specs[2])

    # --------------------------------------------------
    # 11. DISPLAY SEEDED WORKSPACE SUMMARY
    # --------------------------------------------------

    print("\n========================================")
    print(" DEVELOPMENT WORKSPACE SEEDING COMPLETE")
    print("========================================")

    print(f"User ID: {user_id}")
    print(f"Business ID: {business_id}")
    print(f"Client ID: {client_id}")

    print("\nTenantMembership:")
    print(f"  Manager: {existing_membership.membership_id}")

    print("\nStaff associations:")
    print(f"  Receptionist: {receptionist.staff_id}")
    print(f"  Supervisor: {supervisor.staff_id}")
    print(f"  Attendant: {attendant.staff_id}")

    print("\nDepartments:")
    print(f"  Front Office: {front_office_department.department_id}")
    print(f"  Housekeeping: {housekeeping_department.department_id}")

    print(f"\nMain Building: {main_building.location_id}")

    print("\nAll four development workspace associations are ready.")
    print("========================================\n")




logger = logging.getLogger(__name__)

async def run_task_schedule_worker(
    app: FastAPI,
    stop_event: asyncio.Event,
    interval_seconds: float,
) -> None:
    """
    Periodically execute due task schedules.

    Tenant discovery and schedule processing are handled
    internally by TaskScheduleRunner.
    """

    runner = app.state.task_schedule_runner

    logger.info(
        "Task schedule worker started. Interval: %s seconds",
        interval_seconds,
    )

    while not stop_event.is_set():

        try:
            # The runner is synchronous, so execute it outside
            # FastAPI's event-loop thread.
            result = await asyncio.to_thread(
                runner.run_all_due_schedules
            )

            logger.info(
                "Task schedule runner completed: %s",
                result,
            )

        except Exception:
            logger.exception(
                "Unexpected error during task schedule execution"
            )

        # Wait until the next interval, or exit immediately
        # when the application requests shutdown.
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval_seconds,
            )

        except asyncio.TimeoutError:
            pass

    logger.info("Task schedule worker stopped.")




@asynccontextmanager
async def lifespan(app: FastAPI):

    # 1. Initialize development data.
    seed_development_user()

    # 2. Read scheduler interval from environment.
    scheduler_interval = float(
        os.getenv(
            "TASK_SCHEDULER_INTERVAL_SECONDS",
            "30",
        )
    )

    if scheduler_interval <= 0:
        raise ValueError(
            "TASK_SCHEDULER_INTERVAL_SECONDS must be greater than zero"
        )

    # 3. Create the worker shutdown signal.
    stop_event = asyncio.Event()

    # 4. Start the background worker.
    worker_task = asyncio.create_task(
        run_task_schedule_worker(
            app=app,
            stop_event=stop_event,
            interval_seconds=scheduler_interval,
        ),
        name="task-schedule-worker",
    )

    try:
        yield

    finally:
        # 5. Request graceful worker shutdown.
        stop_event.set()

        # 6. Wait for the current execution to finish.
        await worker_task




app = FastAPI(
    title="RAG + Agent API",
    lifespan=lifespan,
)



FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
print("CORS ALLOWED ORIGINS:", FRONTEND_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ],

    allow_headers=[
        "Content-Type",
        "X-Actor-Type",
        "X-Staff-ID",
    ],
)



pipeline_instance = None


pipeline_instance = RAGPipeline(
    embedding_model=None,
    llm=None,
    retriever=retrieve_top_k
)

# ------------------------------
# Root
# ------------------------------
@app.get("/")
def root():
    return {"message": "RAG API is running", "docs": "/docs"}


@app.on_event("startup")
def startup_event():
    print("🚀 App started successfully")



@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "HOMS API",
    }


@app.get("/{business_id}/welcome")
def get_welcome(business_id: str):

    config = get_business_config(business_id)
    welcome_text = generate_welcome_message(config)

    return {
        "message": welcome_text,
        "suggestions": [
            "Is breakfast included?",
            "What is check-in time?",
            "What facilities are available?"
        ]
    }


from pydantic import BaseModel
from typing import Optional

@app.post("/{business_id}/{client_id}/service-request")
def create_request(
    business_id: str,
    client_id: str,
    req: ServiceRequestCreate,
    *,
    actor_context:ActorContext
):

    try:
        record = request_service.create_domain_request(
            room_number=req.room_number,
            request_type=req.request_type,
            business_id=business_id,
            client_id=client_id,
            quantity=req.quantity,
            unit=req.unit,
            display_text=req.display_text,
            category=req.category,
            description=req.description,
            parent_request_id=req.parent_request_id,
            actor_context=actor_context
        )

        response = serialize_service_request(
            record,
            request_service.room_service
        )

        return {
            "success": True,
            "request": response
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

# @app.post("/{business_id}/{client_id}/service-request")
# def service_request(
#     business_id: str,
#     client_id: str,
#     req: ServiceRequestCreate
# ):

#     print("=" * 70)
#     print("SERVICE REQUEST ENDPOINT HIT")
#     print("BUSINESS:", business_id)
#     print("CLIENT:", client_id)
#     print("REQUEST BODY:", req)
#     print("=" * 70)

#     # Current storage supports room-based requests only.
#     if req.room_number is None:
#         raise HTTPException(
#             status_code=422,
#             detail="Public-area requests are not supported yet."
#         )

#     # Map the new input schema to the existing service interface.
#     result = create_service_request(
#         room_number=req.room_number,
#         request_type=req.request_type,
#         business_id=business_id,
#         client_id=client_id,
#         quantity=req.quantity if req.quantity is not None else 1,
#         unit=req.unit,
#         display_text=req.display_text or req.description or req.request_type
#     )

#     print("=" * 70)
#     print("CREATED SERVICE REQUEST")
#     print("RESULT:", result)
#     print("=" * 70)

#     return {
#         "success": True,
#         "request": result
#     }

@app.get("/{business_id}/{client_id}/requests")
def requests(
    business_id: str,
    client_id: str,
    *,
    actor_context:ActorContext
):

    return ServiceRequestService.list_domain_requests(
        business_id,
        client_id,
        actor_context=actor_context
    )

# @app.get("/{business_id}/{client_id}/requests")

# def requests(business_id: str, client_id : str):

#     return get_all_requests(business_id, client_id)

# class RequestStatusUpdate(BaseModel):

#     request_id: str

#     status: str


@app.patch("/{business_id}/{client_id}/request-status")
def request_status(
    business_id: str,
    client_id: str,
    req: LegacyServiceRequestStatusUpdate
):

    # Translate frontend status into domain status.
    status_mapping = {
        "in_progress": ServiceRequestStatus.IN_PROGRESS,
        "completed": ServiceRequestStatus.RESOLVED
    }

    new_status = status_mapping.get(req.status)

    if new_status is None:
        return {
            "success": False,
            "message": "Invalid status"
        }

    result = ServiceRequestService.update_domain_status(
        request_id=req.request_id,
        new_status=new_status,
        business_id=business_id,
        client_id=client_id
    )

    if not result["success"]:

        if result["reason"] == "request_not_found":
            return {
                "success": False,
                "message": "Request not found"
            }

        return {
            "success": False,
            "message": "Invalid status",
            "current_status": result.get("current_status")
        }

    return {
        "success": True,
        "request": result["request"]
    }





@app.get("/explore/{client_id}")
def explore_places(client_id: str):

    places = HOTEL_EXPLORE.get(
        client_id.lower(),
        []
    )
    return{
        "places": places
    }

@app.get("/branches/{client_id}")

def hotel_branches(client_id: str):

    branches = HOTEL_BRANCHES.get(
        client_id.lower(),
        []
    )

    return {
        "branches": branches
    }

# ------------------------------
# Upload document(chnage it to include business-id for multi tenant architecture)
# ------------------------------
DATA_DIR = "data/documents"


import os






@app.post("/{business_id}/{client_id}/upload")
def upload_document(
    business_id: str,
    client_id: str,
    file: UploadFile = File(...)
):

    folder = os.path.join(DATA_DIR, business_id, client_id)

    os.makedirs(folder, exist_ok=True)

    file_path = os.path.join(folder, file.filename)
    print("Saving file to:", file_path)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    #state.reload()

    return {
        "message": f"{file.filename} uploaded for {business_id}/{client_id}"
    }


@app.post("/reindex")
def reindex():
    state.reload()
    return {"status": "embeddings rebuilt"}


@app.get("/documents")
def list_documents():

    result = {}

    for business in os.listdir(DATA_DIR):

        business_path = os.path.join(DATA_DIR, business)

        if os.path.isdir(business_path):

            result[business] = []

            for client in os.listdir(business_path):

                client_path = os.path.join(business_path, client)

                if os.path.isdir(client_path):
                    result[business].append(client)

    return result

# ------------------------------
# Delete document
# ------------------------------
class DeleteRequest(BaseModel):
    filename: str
    business: str


@app.delete("/documents")
def delete_document(req: DeleteRequest):

    file_path = os.path.join(DATA_DIR, req.business, req.filename)

    if not os.path.exists(file_path):
        return {"error": "File not found"}

    os.remove(file_path)

    state.reload()

    return {"message": f"{req.filename} deleted from {req.business}"}



@app.post("/{business_id}/{client_id}/query")
def query_with_agent(
    business_id: str,
    client_id: str,
    req: QueryRequest
):

     # auto detect if question belongs to another domain
    detected = detect_business(req.question)

    # if detected in state.indices:
    #     business_id = detected

    # agent = RAGAgent(pipeline)
    #pipeline = get_pipeline()
    agent = RAGAgent(pipeline_instance)

    
    try:
        index = state.get_index(business_id, client_id)
    except Exception as e:
        print("❌ INDEX ERROR:", e)
        return {"answer": "Error loading documents."}

    if not index:
        return {"answer": "No documents found for this client."}


    
    executor = AgentExecutor(agent, index)

    result = executor.run(req.question, business_id, client_id)

    print("🌐 APP QUESTION:", repr(req.question))
    print("🌐 EXECUTOR RESULT TYPE:", type(result).__name__)
    # print("🌐 EXECUTOR RESULT:", repr(result))

    if isinstance(result, dict):
        print("🌐 RAW ANSWER:", repr(result.get("answer")))

    if result is None:
        print("❌ ERROR: executor returned None")
        return {
            "answer": "Something went wrong. Please try again.",
            "sources": [],
            "retrieval": {},
        }

    # 🔥 FIX: ensure answer is string
    if isinstance(result.get("answer"), tuple):
        result["answer"] = result["answer"][0]

    if not result.get("answer"):
        result["answer"] = "I cannot find this information in the provided documents."

    safe_result = sanitize_for_json(result)

    return safe_result




# Expose the existing service instances to API routes.
app.state.session_service = session_service
app.state.authentication_service = authentication_service
app.state.actor_resolution_service = actor_resolution_service
app.state.room_service = room_service
app.state.location_service = location_service
app.state.department_service = department_service
app.state.staff_service = staff_service
app.state.work_assignment_service = work_assignment_service
app.state.operational_task_service = operational_task_service
app.state.task_schedule_service = task_schedule_service
app.state.service_request_service = request_service
app.state.task_schedule_occurrence_service = (
    task_schedule_occurrence_service
)
app.state.tenant_membership_service = tenant_membership_service
app.state.guest_session_service = guest_session_service
app.state.task_schedule_runner = task_schedule_runner


# Register authentication routes.
app.include_router(auth_router)
app.include_router(room_router)
app.include_router(location_router)
app.include_router(department_router)
app.include_router(staff_router)
app.include_router(work_assignment_router)
app.include_router(operational_task_router)
app.include_router(task_schedule_router)
app.include_router(service_request_router)
app.include_router(task_schedule_occurrence_router)
app.include_router(guest_session_router)



for route in app.routes:
    if getattr(route, "path", None) == "/{business_id}/{client_id}/rooms":
        print(
            route.path,
            route.methods,
            route.endpoint.__module__,
            route.endpoint.__name__,
        )



print(
    "APP ROOM SERVICE:",
    id(app.state.room_service)
)

print(
    "APP MEMBERSHIP SERVICE:",
    id(app.state.room_service.authorization_policy.tenant_membership_service)
)

print(
    "APP MEMBERSHIP REPOSITORY:",
    id(
        app.state.room_service.authorization_policy
        .tenant_membership_service.membership_repository
    )
)

print(
    "APP SEEDED MEMBERSHIP REPOSITORY:",
    id(tenant_membership_service.membership_repository)
)

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload = True)