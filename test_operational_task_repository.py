
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.operational_tasks import (
    OperationalTaskRecord,
    OperationalTaskStatus,
    TaskPriority,
    TaskPrioritySource,
    TaskSourceType,
    InMemoryOperationalTaskRepository,
)


def make_task(**overrides):

    now = datetime.now(timezone.utc)

    data = {
        "task_id": uuid4(),
        "business_id": "hotel",
        "client_id": "gardenia",
        "department_id": uuid4(),

        "title": "Clean Room 305",
        "description": None,

        "priority": TaskPriority.NORMAL,
        "priority_source": TaskPrioritySource.SYSTEM,

        "requires_verification": False,
        "status": OperationalTaskStatus.OPEN,

        "source_type": TaskSourceType.MANUAL,

        "created_by_type": "system",
        "created_by_id": "system:development",

        "created_at": now,
        "updated_at": now,
    }

    data.update(overrides)

    return OperationalTaskRecord(**data)


# ------------------------------------------
# TEST 1: ADD
# ------------------------------------------

def test_add_task():

    repository = InMemoryOperationalTaskRepository()
    task = make_task()

    result = repository.add(task)

    assert result == task
    assert len(repository.storage) == 1


def test_add_rejects_invalid_record():

    repository = InMemoryOperationalTaskRepository()

    with pytest.raises(TypeError):
        repository.add("not a task")


def test_add_rejects_duplicate_task_id():

    repository = InMemoryOperationalTaskRepository()
    task = make_task()

    repository.add(task)

    duplicate = task.model_copy()

    with pytest.raises(
        ValueError,
        match="Duplicate task ID"
    ):
        repository.add(duplicate)


# ------------------------------------------
# TEST 2: GET BY ID
# ------------------------------------------

def test_get_task_by_id():

    repository = InMemoryOperationalTaskRepository()
    task = make_task()

    repository.add(task)

    result = repository.get_by_id(
        task.task_id,
        "hotel",
        "gardenia"
    )

    assert result == task


def test_get_task_rejects_wrong_tenant():

    repository = InMemoryOperationalTaskRepository()
    task = make_task()

    repository.add(task)

    result = repository.get_by_id(
        task.task_id,
        "hotel",
        "another_client"
    )

    assert result is None


def test_get_unknown_task_returns_none():

    repository = InMemoryOperationalTaskRepository()

    result = repository.get_by_id(
        uuid4(),
        "hotel",
        "gardenia"
    )

    assert result is None


# ------------------------------------------
# TEST 3: LIST BY TENANT
# ------------------------------------------

def test_list_tasks_by_tenant():

    repository = InMemoryOperationalTaskRepository()

    task1 = make_task()
    task2 = make_task()
    task3 = make_task(client_id="another_client")

    repository.add(task1)
    repository.add(task2)
    repository.add(task3)

    result = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert len(result) == 2
    assert task1 in result
    assert task2 in result
    assert task3 not in result


def test_list_tasks_for_empty_tenant():

    repository = InMemoryOperationalTaskRepository()

    result = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert result == []


# ------------------------------------------
# TEST 4: UPDATE
# ------------------------------------------

def test_update_existing_task():

    repository = InMemoryOperationalTaskRepository()

    task = make_task()
    repository.add(task)

    updated_task = task.model_copy(
        update={
            "status": OperationalTaskStatus.IN_PROGRESS
        }
    )

    result = repository.update(task, updated_task)

    assert result == updated_task
    assert len(repository.storage) == 1
    assert repository.storage[0].status == OperationalTaskStatus.IN_PROGRESS


def test_update_rejects_unknown_task():

    repository = InMemoryOperationalTaskRepository()

    task = make_task()
    updated_task = task.model_copy(
        update={
            "status": OperationalTaskStatus.IN_PROGRESS
        }
    )

    with pytest.raises(
        ValueError,
        match="does not exist"
    ):
        repository.update(task, updated_task)


def test_update_rejects_identity_change():

    repository = InMemoryOperationalTaskRepository()

    task = make_task()
    repository.add(task)

    updated_task = task.model_copy(
        update={
            "task_id": uuid4()
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(task, updated_task)


def test_update_rejects_tenant_change():

    repository = InMemoryOperationalTaskRepository()

    task = make_task()
    repository.add(task)

    updated_task = task.model_copy(
        update={
            "client_id": "another_client"
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(task, updated_task)


def test_update_rejects_invalid_record_types():

    repository = InMemoryOperationalTaskRepository()
    task = make_task()
    repository.add(task)

    with pytest.raises(TypeError):
        repository.update(task, "invalid")


# ------------------------------------------
# TEST 5: STORAGE INJECTION
# ------------------------------------------

def test_repository_accepts_external_storage():

    storage = []
    repository = InMemoryOperationalTaskRepository(
        storage=storage
    )

    task = make_task()
    repository.add(task)

    assert storage[0] == task
    assert repository.storage is storage
