
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo
from agent.actor_context import ActorContext

from agent.task_schedules import (
    ScheduleFrequency,
    TaskScheduleRecord,
    Weekday,
)
from agent.operational_tasks import TaskPriority
from agent.actor_context import ActorContext
from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.task_schedule_authorization_policy import TaskScheduleAuthorizationPolicy
from agent.permissions import Permission
from agent.scheduler_capability import SchedulerCapability

_UNSET = object()


class TaskScheduleService:

    def __init__(
        self,
        repository,
        department_service,
        room_service,
        location_service,
        activity_log_service,
        authorization_policy: TaskScheduleAuthorizationPolicy,
        scheduler_capability: SchedulerCapability,
        clock=None,
    ):
        self.repository = repository
        self.department_service = department_service
        self.room_service = room_service
        self.location_service = location_service
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.authorization_policy = authorization_policy
        self.activity_log_service=activity_log_service
        self._scheduler_capability=scheduler_capability

    # --------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------

    def _validate_tenant(
        self,
        business_id: str,
        client_id: str,
    ) -> None:
        if not isinstance(business_id, str) or not business_id.strip():
            raise ValueError("business_id cannot be empty")

        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id cannot be empty")



    def _validate_scheduler_capability(
        self,
        scheduler_capability: SchedulerCapability,
    ) -> None:

        if (
            not isinstance(scheduler_capability, SchedulerCapability)
            or scheduler_capability is not self._scheduler_capability
        ):
            raise PermissionError(
                "Unauthorized scheduler operation"
            )

        

    def _now(self) -> datetime:
        now = self.clock()

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Clock must return a timezone-aware datetime")

        return now.astimezone(timezone.utc)


    def _log_schedule_activity(
        self,
        *,
        schedule: TaskScheduleRecord,
        actor_context: ActorContext,
        action: str,
        description: str,
        changes: dict | None = None,
    ):
        return self.activity_log_service.log_activity(
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action=action,
            category=ActivityCategory.TASK_SCHEDULE,
            entity_type="task_schedule",
            entity_id=str(schedule.schedule_id),
            description=description,
            changes=changes,
        )

    def _validate_department(
        self,
        department_id: UUID,
        business_id: str,
        client_id: str,
    ) -> None:
        self.department_service.validate_active_department(
            department_id,
            business_id,
            client_id,
        )

    def _validate_room(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
    ) -> None:
        room = self.room_service.get_room_by_id(
            room_id,
            business_id,
            client_id,
        )

        if room is None:
            raise ValueError("Room does not exist within this tenant")

        if hasattr(room, "availability_status"):
            if room.availability_status.value == "out_of_order":
                raise ValueError("Out-of-order rooms cannot receive new schedules")

    def _validate_location(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
        actor_context :ActorContext
    ) -> None:
        location = self.location_service.get_location(
            location_id,
            business_id,
            client_id,
            actor_context=actor_context
        )

        if not location.is_active:
            raise ValueError("Inactive locations cannot receive new schedules")

    # --------------------------------------------------
    # RECURRENCE CALCULATION
    # --------------------------------------------------

    def _matches_recurrence(
        self,
        current_date: date,
        *,
        frequency: ScheduleFrequency,
        start_date: date,
        interval_value: int | None,
        days_of_week: tuple[Weekday, ...],
        day_of_month: int | None,
    ) -> bool:

        if frequency == ScheduleFrequency.DAILY:
            return True

        if frequency == ScheduleFrequency.WEEKLY:
            weekday_names = {
                0: Weekday.MONDAY,
                1: Weekday.TUESDAY,
                2: Weekday.WEDNESDAY,
                3: Weekday.THURSDAY,
                4: Weekday.FRIDAY,
                5: Weekday.SATURDAY,
                6: Weekday.SUNDAY,
            }

            return weekday_names[current_date.weekday()] in days_of_week

        if frequency == ScheduleFrequency.MONTHLY:
            return current_date.day == day_of_month

        if frequency == ScheduleFrequency.CUSTOM_INTERVAL:
            elapsed_days = (current_date - start_date).days

            return (
                elapsed_days >= 0
                and elapsed_days % interval_value == 0
            )

        raise ValueError("Unsupported schedule frequency")

    def _calculate_next_run_at(
        self,
        *,
        frequency: ScheduleFrequency,
        interval_value: int | None,
        days_of_week: tuple[Weekday, ...],
        day_of_month: int | None,
        run_at: time,
        timezone_name: str,
        start_date: date,
        end_date: date | None,
        after: datetime,
    ) -> datetime | None:

        if after.tzinfo is None or after.utcoffset() is None:
            raise ValueError("Reference datetime must be timezone-aware")

        zone = ZoneInfo(timezone_name)
        after_utc = after.astimezone(timezone.utc)
        local_after = after_utc.astimezone(zone)

        candidate_date = max(start_date, local_after.date())

        while end_date is None or candidate_date <= end_date:

            if self._matches_recurrence(
                candidate_date,
                frequency=frequency,
                start_date=start_date,
                interval_value=interval_value,
                days_of_week=days_of_week,
                day_of_month=day_of_month,
            ):
                local_naive = datetime.combine(
                    candidate_date,
                    run_at,
                )

                local_candidate = local_naive.replace(
                    tzinfo=zone,
                    fold=0,
                )

                candidate_utc = local_candidate.astimezone(timezone.utc)

                # Skip nonexistent local times during daylight-saving transitions.
                round_trip = candidate_utc.astimezone(zone).replace(
                    tzinfo=None
                )

                if round_trip == local_naive and candidate_utc > after_utc:
                    return candidate_utc

            candidate_date += timedelta(days=1)

        return None

    def _calculate_from_record(
        self,
        schedule: TaskScheduleRecord,
        after: datetime,
    ) -> datetime | None:

        return self._calculate_next_run_at(
            frequency=schedule.frequency,
            interval_value=schedule.interval_value,
            days_of_week=schedule.days_of_week,
            day_of_month=schedule.day_of_month,
            run_at=schedule.run_at,
            timezone_name=schedule.timezone,
            start_date=schedule.start_date,
            end_date=schedule.end_date,
            after=after,
        )

    # --------------------------------------------------
    # CREATE
    # --------------------------------------------------

    def create_schedule(
        self,
        *,
        business_id: str,
        client_id: str,
        name: str,
        department_id: UUID,
        frequency: ScheduleFrequency,
        run_at: time,
        timezone: str,
        start_date: date,
        actor_context:ActorContext,
        requires_verification: bool = False,
        room_id: UUID | None = None,
        location_id: UUID | None = None,
        description: str | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        interval_value: int | None = None,
        days_of_week: tuple[Weekday, ...] = (),
        day_of_month: int | None = None,
        end_date: date | None = None,
    ) -> TaskScheduleRecord:

        self._validate_tenant(business_id, client_id)

        self.authorization_policy.authorize_schedule_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_CREATE,
            business_id=business_id,
            client_id=client_id,
        )

        if room_id is not None and location_id is not None:
            raise ValueError(
                "A schedule cannot target both a room and a location"
            )

        self._validate_department(
            department_id,
            business_id,
            client_id,
        )

        if room_id is not None:
            self._validate_room(room_id, business_id, client_id)

        if location_id is not None:
            self._validate_location(location_id, business_id, client_id, actor_context,)

        now = self._now()

        # Construct a temporary validated record so recurrence configuration
        # is checked by the model before calculating the first occurrence.
        schedule_data = {
            "business_id": business_id,
            "client_id": client_id,
            "name": name,
            "department_id": department_id,
            "room_id": room_id,
            "location_id": location_id,
            "description": description,
            "priority": priority,
            "requires_verification": requires_verification,
            "frequency": frequency,
            "interval_value": interval_value,
            "days_of_week": days_of_week,
            "day_of_month": day_of_month,
            "run_at": run_at,
            "timezone": timezone,
            "start_date": start_date,
            "end_date": end_date,
            "next_run_at": now,
            "is_active": True,
            "created_by_id": actor_context.actor_id,
            "created_at": now,
            "updated_at": now,
        }

        # Validate all schedule fields before recurrence calculation.
        validated = TaskScheduleRecord(**schedule_data)

        next_run_at = self._calculate_from_record(
            validated,
            now,
        )

        if next_run_at is None:
            raise ValueError(
                "No future occurrence exists within the schedule date range"
            )

        final_data = validated.model_dump()
        final_data["next_run_at"] = next_run_at

        schedule = TaskScheduleRecord(**final_data)

        saved_schedule = self.repository.add(schedule)

        self._log_schedule_activity(
            schedule=saved_schedule,
            actor_context=actor_context,
            action="created",
            description="Task schedule created",
        )

        return saved_schedule

    # --------------------------------------------------
    # RETRIEVE
    # --------------------------------------------------


    def _get_existing_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
    ) -> TaskScheduleRecord:

        self._validate_tenant(business_id, client_id)

        schedule = self.repository.get_by_id(
            schedule_id,
            business_id,
            client_id,
        )

        if schedule is None:
            raise ValueError(
                "Task schedule does not exist within this tenant"
            )

        return schedule


    def get_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext
    ) -> TaskScheduleRecord:

        

        self.authorization_policy.authorize_schedule_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id=business_id,
            client_id=client_id,
            target_schedule_id=schedule_id,
        )

        self._validate_tenant(business_id, client_id)

        schedule = self._get_existing_schedule(
            schedule_id,
            business_id,
            client_id,
        )

        if schedule is None:
            raise ValueError("Task schedule does not exist within this tenant")

        return schedule



    def get_schedule_for_runner(
        self,
        *,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleRecord:

        self._validate_scheduler_capability(scheduler_capability)

        self._validate_tenant(business_id, client_id)

        return self._get_existing_schedule(
            schedule_id,
            business_id.strip(),
            client_id.strip(),
        )

    # --------------------------------------------------
    # LIST
    # --------------------------------------------------


    def list_active_schedules_for_runner(
        self,
        *,
        business_id: str,
        client_id: str,
        scheduler_capability: SchedulerCapability,
    ) -> list[TaskScheduleRecord]:

        self._validate_scheduler_capability(scheduler_capability)

        if not isinstance(business_id, str) or not business_id.strip():
            raise ValueError("business_id is required")

        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id is required")

        return self.repository.list_active_by_tenant(
            business_id=business_id.strip(),
            client_id=client_id.strip(),
        )




    def list_runnable_tenant_pairs_for_runner(
        self,
        *,
        scheduler_capability: SchedulerCapability,
    ) -> list[tuple[str, str]]:
        """
        Return unique tenant pairs having active schedules
        with a scheduled next execution.

        This operation is restricted to the trusted scheduler.
        """

        # 1. Validate trusted scheduler access.
        self._validate_scheduler_capability(scheduler_capability)

        # 2. Discover eligible tenants through the repository.
        return self.repository.list_runnable_tenant_pairs()



    def list_schedules(
        self,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext,
        include_inactive: bool = True,
    ) -> list[TaskScheduleRecord]:

        self.authorization_policy.authorize_schedule_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )

        self._validate_tenant(business_id, client_id)

        if include_inactive:
            return self.repository.list_by_tenant(
                business_id,
                client_id,
            )

        return self.repository.list_active_by_tenant(
            business_id,
            client_id,
        )

    # --------------------------------------------------
    # UPDATE
    # --------------------------------------------------

    

    def update_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        *,
        name: Any = _UNSET,
        description: Any = _UNSET,
        department_id: Any = _UNSET,
        room_id: Any = _UNSET,
        location_id: Any = _UNSET,
        priority: Any = _UNSET,
        requires_verification: Any = _UNSET,
        frequency: Any = _UNSET,
        interval_value: Any = _UNSET,
        days_of_week: Any = _UNSET,
        day_of_month: Any = _UNSET,
        run_at: Any = _UNSET,
        timezone: Any = _UNSET,
        start_date: Any = _UNSET,
        end_date: Any = _UNSET,
        actor_context:ActorContext,

    ) -> TaskScheduleRecord:

        

        changes = {
            "name": name,
            "description": description,
            "department_id": department_id,
            "room_id": room_id,
            "location_id": location_id,
            "priority": priority,
            "requires_verification": requires_verification,
            "frequency": frequency,
            "interval_value": interval_value,
            "days_of_week": days_of_week,
            "day_of_month": day_of_month,
            "run_at": run_at,
            "timezone": timezone,
            "start_date": start_date,
            "end_date": end_date,
        }

        supplied_changes = {
            field: value
            for field, value in changes.items()
            if value is not _UNSET
        }

        ordinary_fields = {
            "name",
            "description",
            "department_id",
            "room_id",
            "location_id",
            "priority",
            "requires_verification",
        }
    
        recurrence_fields = {
            "frequency",
            "interval_value",
            "days_of_week",
            "day_of_month",
            "run_at",
            "timezone",
            "start_date",
            "end_date",
        }
    
        ordinary_changes = ordinary_fields.intersection(supplied_changes)
        recurrence_changes = recurrence_fields.intersection(supplied_changes)

        if ordinary_changes:
            self.authorization_policy.authorize_schedule_action(
                actor=actor_context,
                permission=Permission.TASK_SCHEDULE_UPDATE,
                business_id=business_id,
                client_id=client_id,
                target_schedule_id=schedule_id,
            )

        if recurrence_changes:
            self.authorization_policy.authorize_schedule_action(
                actor=actor_context,
                permission=Permission.TASK_SCHEDULE_RESCHEDULE,
                business_id=business_id,
                client_id=client_id,
                target_schedule_id=schedule_id,
            )

        if not supplied_changes:
            raise ValueError("No schedule updates were provided")


        existing = self._get_existing_schedule(
            schedule_id,
            business_id,
            client_id,
        )

        updated_data = existing.model_dump()
        updated_data.update(supplied_changes)

        if (
            updated_data["room_id"] is not None
            and updated_data["location_id"] is not None
        ):
            raise ValueError(
                "A schedule cannot target both a room and a location"
            )

        if department_id is not _UNSET:
            self._validate_department(
                updated_data["department_id"],
                business_id,
                client_id,
            )

        if room_id is not _UNSET and room_id is not None:
            self._validate_room(room_id, business_id, client_id)

        if location_id is not _UNSET and location_id is not None:
            self._validate_location(
                location_id,
                business_id,
                client_id,
                actor_context,
            )

        now = self._now()
        updated_data["updated_at"] = now

        recurrence_fields = {
            "frequency",
            "interval_value",
            "days_of_week",
            "day_of_month",
            "run_at",
            "timezone",
            "start_date",
            "end_date",
        }

        if recurrence_fields.intersection(supplied_changes):
            # Validate the new configuration before calculating its occurrence.
            temporary_data = updated_data.copy()
            temporary_data["next_run_at"] = now

            temporary_schedule = TaskScheduleRecord(**temporary_data)

            next_run_at = self._calculate_from_record(
                temporary_schedule,
                now,
            )

            

            updated_data["next_run_at"] = next_run_at

        updated_schedule = TaskScheduleRecord(**updated_data)

        saved_schedule = self.repository.update(
            schedule_id,
            business_id,
            client_id,
            updated_schedule,
        )

        self._log_schedule_activity(
            schedule=saved_schedule,
            actor_context=actor_context,
            action="updated",
            description="Task schedule updated",
            changes={
                field: {
                    "old": (
                        getattr(existing, field).isoformat()
                        if isinstance(getattr(existing, field), (date, datetime, time))
                        else getattr(existing, field)
                    ),
                    "new": (
                        getattr(saved_schedule, field).isoformat()
                        if isinstance(getattr(saved_schedule, field), (date, datetime, time))
                        else getattr(saved_schedule, field)
                    ),
                }
                for field in supplied_changes
            },
        )

        return saved_schedule



    def advance_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        next_run_at: datetime | None,
        *,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleRecord:

        self._validate_scheduler_capability(scheduler_capability)

        system_actor_context = ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:task-schedule-runner",
        )

        existing = self._get_existing_schedule(
            schedule_id,
            business_id,
            client_id,
        )

        updated_schedule = TaskScheduleRecord(
            **{
                **existing.model_dump(),
                "next_run_at": next_run_at,
                "updated_at": self._now(),
            }
        )
        print("ADVANCING SCHEDULE TO:", next_run_at)

        saved_schedule = self.repository.update(
            schedule_id,
            business_id,
            client_id,
            updated_schedule,
        )

        self._log_schedule_activity(
            schedule=saved_schedule,
            actor_context=system_actor_context,
            action="advanced",
            description="Task schedule advanced by automated runner",
            changes={
                "next_run_at": {
                    "old": existing.next_run_at.isoformat()
                    if existing.next_run_at else None,
                    "new": saved_schedule.next_run_at.isoformat()
                    if saved_schedule.next_run_at else None,
                }
            },
        )

        return saved_schedule

    # --------------------------------------------------
    # DEACTIVATE
    # --------------------------------------------------

    def deactivate_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext,
    ) -> TaskScheduleRecord:


        self.authorization_policy.authorize_schedule_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_DEACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_schedule_id=schedule_id,
        )

        existing = self._get_existing_schedule(
            schedule_id,
            business_id,
            client_id,
        )

        if not existing.is_active:
            return existing

        updated_data = existing.model_dump()
        updated_data["is_active"] = False
        updated_data["updated_at"] = self._now()

        updated_schedule = TaskScheduleRecord(**updated_data)

        saved_schedule = self.repository.update(
            schedule_id,
            business_id,
            client_id,
            updated_schedule,
        )

        self._log_schedule_activity(
            schedule=saved_schedule,
            actor_context=actor_context,
            action="deactivated",
            description="Task schedule deactivated",
            changes={
                "is_active": {
                    "old": True,
                    "new": False,
                }
            },
        )

        return saved_schedule

    # --------------------------------------------------
    # ACTIVATE
    # --------------------------------------------------

    def activate_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext,
    ) -> TaskScheduleRecord:


        self.authorization_policy.authorize_schedule_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_ACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_schedule_id=schedule_id,
        )

        existing = self._get_existing_schedule(
            schedule_id,
            business_id,
            client_id,
        )

        if existing.is_active:
            return existing

        now = self._now()

        next_run_at = self._calculate_from_record(
            existing,
            now,
        )

        if next_run_at is None:
            raise ValueError(
                "No future occurrence exists within the schedule date range"
            )

        updated_data = existing.model_dump()
        updated_data["is_active"] = True
        updated_data["next_run_at"] = next_run_at
        updated_data["updated_at"] = now

        updated_schedule = TaskScheduleRecord(**updated_data)

        saved_schedule = self.repository.update(
            schedule_id,
            business_id,
            client_id,
            updated_schedule,
        )

        self._log_schedule_activity(
            schedule=saved_schedule,
            actor_context=actor_context,
            action="activated",
            description="Task schedule activated",
            changes={
                "is_active": {
                    "old": False,
                    "new": True,
                },
                "next_run_at": {
                    "old": existing.next_run_at.isoformat()
                    if existing.next_run_at else None,
                    "new": saved_schedule.next_run_at.isoformat()
                    if saved_schedule.next_run_at else None,
                },
            },
        )

        return saved_schedule



    def get_due_run_times(
        self,
        schedule: TaskScheduleRecord,
        now: datetime,
    ) -> tuple[list[datetime], datetime | None]:

        if not isinstance(schedule, TaskScheduleRecord):
            raise ValueError("schedule must be a TaskScheduleRecord")

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        now_utc = now.astimezone(timezone.utc)

        if not schedule.is_active:
            raise ValueError("Cannot process an inactive schedule")

        if schedule.next_run_at is None:
            return [], None

        due_run_times = []
        candidate = schedule.next_run_at

        while candidate <= now_utc:
            due_run_times.append(candidate)

            candidate = self._calculate_from_record(
                schedule,
                candidate,
            )

            if candidate is None:
                break

        if candidate is not None and candidate <= now_utc:
            raise ValueError(
                "Recurrence calculation did not advance beyond the current time"
            )

        return due_run_times, candidate
