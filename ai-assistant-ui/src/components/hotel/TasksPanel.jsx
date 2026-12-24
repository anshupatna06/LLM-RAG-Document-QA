import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./TasksPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

async function tenantApiRequest({
  business,
  client,
  association,
  path,
  method = "GET",
  body,
}) {
  if (!business || !client) {
    throw new Error("Missing business or client information.");
  }


  const headers = getActorHeaders(association);

  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  const response = await fetch(
    `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}${path}`,
    {
      method,
      credentials: "include",
      headers,
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    }
  );

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      data.detail || `Request failed with status ${response.status}.`
    );
  }

  return data;
}

const STATUS_LABELS = {
  open: "Open",
  in_progress: "In Progress",
  awaiting_verification: "Awaiting Verification",
  completed: "Completed",
  cancelled: "Cancelled",
};

const PRIORITY_LABELS = {
  low: "Low",
  normal: "Normal",
  high: "High",
  urgent: "Urgent",
};

function formatDate(value) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "—";

  return date.toLocaleString([], {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

export default function TasksPanel({
  business,
  client,
  association,
}) {
  const actorType = association?.actor_type;

  const canViewTasks = hasPermission(
    association,
    "operational_task.view"
  );

  const canCreateTasks = hasPermission(
    association,
    "operational_task.create"
  );

  const canAssignStaff = hasPermission(
    association,
    "work_assignment.assign"
  );

  const canViewAssignments = hasPermission(
    association,
    "work_assignment.view"
  );

  const canDesignateLead = hasPermission(
    association,
    "work_assignment.designate_lead"
  );

  const [tasks, setTasks] = useState([]);
  const [departments, setDepartments] = useState([]);
  const [staff, setStaff] = useState([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [configWarning, setConfigWarning] = useState(null);

  const [filter, setFilter] = useState("all");
  const [searchTerm, setSearchTerm] = useState("");

  // Create-task form state
  const [departmentId, setDepartmentId] = useState("");
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [priority, setPriority] = useState("normal");
  const [requiresVerification, setRequiresVerification] = useState(false);
  const [creatingTask, setCreatingTask] = useState(false);

  // Assignment state
  const [expandedTaskId, setExpandedTaskId] = useState(null);
  const [assignmentsByTask, setAssignmentsByTask] = useState({});
  const [assignmentLoadingTaskId, setAssignmentLoadingTaskId] = useState(null);
  const [selectedStaffByTask, setSelectedStaffByTask] = useState({});
  const [assigningTaskId, setAssigningTaskId] = useState(null);
  const [changingLeadAssignmentId, setChangingLeadAssignmentId] = useState(null);

  const activeDepartments = useMemo(
    () => departments.filter((department) => department.is_active),
    [departments]
  );

  const activeStaff = useMemo(
    () => staff.filter((member) => member.is_active),
    [staff]
  );

  const staffById = useMemo(
    () =>
      Object.fromEntries(
        staff.map((member) => [member.staff_id, member])
      ),
    [staff]
  );

  const loadWorkspaceData = useCallback(async () => {
    if (!business || !client || !association) return;

    setError(null);

    try {

      if (!canViewTasks) {
        throw new Error("You do not have permission to view operational tasks.");
      }
      
      const taskData = await tenantApiRequest({
        business,
        client,
        association,
        path: "/operational-tasks",
      });

      

      setTasks(taskData.tasks || []);

      // These collections are only required for the manager controls.
      // A staff actor who can only view tasks does not need staff or
      // department management data loaded into this panel.
      const [departmentResult, staffResult] = await Promise.allSettled([
        canCreateTasks
          ? tenantApiRequest({
              business,
              client,
              association,
              path: "/departments",
            })
          : Promise.resolve({ departments: [] }),

        canAssignStaff
          ? tenantApiRequest({
              business,
              client,
              association,
              path: "/staff?include_inactive=false",
            })
          : Promise.resolve({ staff: [] }),
      ]);

      const warnings = [];

      if (departmentResult.status === "fulfilled") {
        setDepartments(departmentResult.value.departments || []);
      } else {
        setDepartments([]);
        warnings.push(
          `Departments: ${departmentResult.reason?.message || "Unable to load."}`
        );
      }

      if (staffResult.status === "fulfilled") {
        setStaff(staffResult.value.staff || []);
      } else {
        setStaff([]);
        warnings.push(
          `Staff: ${staffResult.reason?.message || "Unable to load."}`
        );
      }

      setConfigWarning(
        warnings.length ? warnings.join(" ") : null
      );
    } catch (err) {
      console.error("Failed to load operational tasks:", err);
      setError(err.message || "Unable to load operational tasks.");
    } finally {
      setLoading(false);
    }
  }, [
    business,
    client,
    actorType,
    association,
    canViewTasks,
    canCreateTasks,
    canAssignStaff,
  ]);

  useEffect(() => {
    loadWorkspaceData();

    const interval = setInterval(() => {
      loadWorkspaceData();
    }, 50000);

    return () => clearInterval(interval);
  }, [loadWorkspaceData]);

  useEffect(() => {
    if (!departmentId && activeDepartments.length > 0) {
      setDepartmentId(activeDepartments[0].department_id);
    }
  }, [departmentId, activeDepartments]);

  const loadAssignments = useCallback(
    async (taskId) => {
      setAssignmentLoadingTaskId(taskId);

      try {
        const data = await tenantApiRequest({
          business,
          client,
          association,
          path: `/work-assignments/tasks/${encodeURIComponent(taskId)}`,
        });

        setAssignmentsByTask((current) => ({
          ...current,
          [taskId]: data.assignments || [],
        }));
      } catch (err) {
        setError(err.message || "Unable to load task assignments.");
      } finally {
        setAssignmentLoadingTaskId(null);
      }
    },
    [business, client, actorType]
  );

  const toggleAssignments = async (taskId) => {
    if (expandedTaskId === taskId) {
      setExpandedTaskId(null);
      return;
    }

    setExpandedTaskId(taskId);

    if (!assignmentsByTask[taskId]) {
      await loadAssignments(taskId);
    }
  };

  const createTask = async (event) => {
    event.preventDefault();

    if (creatingTask) return;

    if (!departmentId) {
      setError("Please select a department.");
      return;
    }

    if (!title.trim()) {
      setError("Task title is required.");
      return;
    }

    setCreatingTask(true);
    setError(null);

    try {
      await tenantApiRequest({
        business,
        client,
        association,
        path: "/operational-tasks",
        method: "POST",
        body: {
          department_id: departmentId,
          title: title.trim(),
          description: description.trim() || null,
          priority,
          requires_verification: requiresVerification,
        },
      });

      setTitle("");
      setDescription("");
      setPriority("normal");
      setRequiresVerification(false);

      await loadWorkspaceData();
    } catch (err) {
      setError(err.message || "Unable to create task.");
    } finally {
      setCreatingTask(false);
    }
  };

  const assignStaff = async (task) => {
    const staffId = selectedStaffByTask[task.task_id];

    if (!staffId) {
      setError("Please select a staff member.");
      return;
    }

    setAssigningTaskId(task.task_id);
    setError(null);

    try {
      await tenantApiRequest({
        business,
        client,
        association,
        path: "/work-assignments",
        method: "POST",
        body: {
          task_id: task.task_id,
          staff_id: staffId,
        },
      });

      setSelectedStaffByTask((current) => ({
        ...current,
        [task.task_id]: "",
      }));

      await loadAssignments(task.task_id);
    } catch (err) {
      setError(err.message || "Unable to assign staff.");
    } finally {
      setAssigningTaskId(null);
    }
  };

  const designateLead = async (taskId, staffId, assignmentId) => {
    setChangingLeadAssignmentId(assignmentId);
    setError(null);

    try {
      await tenantApiRequest({
        business,
        client,
        association,
        path: `/work-assignments/tasks/${encodeURIComponent(taskId)}/lead`,
        method: "POST",
        body: {
          staff_id: staffId,
        },
      });

      await loadAssignments(taskId);
    } catch (err) {
      setError(err.message || "Unable to designate task lead.");
    } finally {
      setChangingLeadAssignmentId(null);
    }
  };

  const filteredTasks = useMemo(() => {
    const normalizedSearch = searchTerm.trim().toLowerCase();

    return tasks.filter((task) => {
      const matchesStatus =
        filter === "all" || task.status === filter;

      const department = departments.find(
        (item) => item.department_id === task.department_id
      );

      const matchesSearch =
        !normalizedSearch ||
        task.title?.toLowerCase().includes(normalizedSearch) ||
        task.description?.toLowerCase().includes(normalizedSearch) ||
        department?.name?.toLowerCase().includes(normalizedSearch);

      return matchesStatus && matchesSearch;
    });
  }, [tasks, filter, searchTerm, departments]);

  const taskCounts = useMemo(
    () => ({
      total: tasks.length,
      open: tasks.filter((task) => task.status === "open").length,
      inProgress: tasks.filter(
        (task) => task.status === "in_progress"
      ).length,
      awaitingVerification: tasks.filter(
        (task) => task.status === "awaiting_verification"
      ).length,
      completed: tasks.filter(
        (task) => task.status === "completed"
      ).length,
    }),
    [tasks]
  );

  const getDepartmentName = (id) =>
    departments.find((department) => department.department_id === id)?.name ||
    "Department";

  if (loading) {
    return (
      <div className="tasks-page">
        <div className="tasks-loading">Loading operational tasks...</div>
      </div>
    );
  }

  if (error && tasks.length === 0) {
    return (
      <div className="tasks-page">
        <div className="tasks-error">
          <strong>Unable to load the task board</strong>
          <p>{error}</p>
          <button onClick={loadWorkspaceData}>Try again</button>
        </div>
      </div>
    );
  }

  return (
    <div className="tasks-page">
      <div className="tasks-page-header">
        <div>
          <p className="tasks-eyebrow">OPERATIONS</p>
          <h1>Operational Tasks</h1>
          <p className="tasks-subtitle">
            Create tasks, coordinate staff assignments and monitor progress.
          </p>
        </div>

        <button
          className="tasks-refresh-button"
          onClick={loadWorkspaceData}
        >
          Refresh
        </button>
      </div>

      {error && (
        <div className="tasks-inline-error" role="alert">
          {error}
          <button onClick={() => setError(null)}>Dismiss</button>
        </div>
      )}

      {configWarning && (
        <div className="tasks-inline-warning" role="status">
          {configWarning}
        </div>
      )}

      <section className="tasks-stat-grid">
        <div className="tasks-stat-card">
          <span>Total tasks</span>
          <strong>{taskCounts.total}</strong>
        </div>

        <div className="tasks-stat-card">
          <span>Open</span>
          <strong>{taskCounts.open}</strong>
        </div>

        <div className="tasks-stat-card">
          <span>In progress</span>
          <strong>{taskCounts.inProgress}</strong>
        </div>

        <div className="tasks-stat-card">
          <span>Awaiting verification</span>
          <strong>{taskCounts.awaitingVerification}</strong>
        </div>

        <div className="tasks-stat-card">
          <span>Completed</span>
          <strong>{taskCounts.completed}</strong>
        </div>
      </section>

      {canCreateTasks && (
        <section className="tasks-create-card">
          <div className="tasks-section-heading">
            <div>
              <h2>Create a task</h2>
              <p>Add a manual operational task to a department.</p>
            </div>
          </div>

          <form className="tasks-create-form" onSubmit={createTask}>
            <div className="tasks-form-field">
              <label htmlFor="task-title">Task title</label>
              <input
                id="task-title"
                type="text"
                value={title}
                onChange={(event) => setTitle(event.target.value)}
                placeholder="e.g. Prepare room 305"
                maxLength={200}
                required
              />
            </div>

            <div className="tasks-form-field">
              <label htmlFor="task-department">Department</label>
              <select
                id="task-department"
                value={departmentId}
                onChange={(event) => setDepartmentId(event.target.value)}
                required
              >
                <option value="">Select department</option>
                {activeDepartments.map((department) => (
                  <option
                    key={department.department_id}
                    value={department.department_id}
                  >
                    {department.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="tasks-form-field">
              <label htmlFor="task-priority">Priority</label>
              <select
                id="task-priority"
                value={priority}
                onChange={(event) => setPriority(event.target.value)}
              >
                {Object.entries(PRIORITY_LABELS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </div>

            <div className="tasks-form-field tasks-description-field">
              <label htmlFor="task-description">Description</label>
              <textarea
                id="task-description"
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="Add instructions or relevant details..."
                rows={3}
              />
            </div>

            <label className="tasks-checkbox-field">
              <input
                type="checkbox"
                checked={requiresVerification}
                onChange={(event) =>
                  setRequiresVerification(event.target.checked)
                }
              />
              <span>Requires supervisor verification</span>
            </label>

            <div className="tasks-form-actions">
              <button
                type="submit"
                className="tasks-primary-button"
                disabled={
                  creatingTask ||
                  !activeDepartments.length ||
                  !title.trim()
                }
              >
                {creatingTask ? "Creating..." : "Create task"}
              </button>
            </div>
          </form>
        </section>
      )}

      <section className="tasks-board-section">
        <div className="tasks-section-heading tasks-board-heading">
          <div>
            <h2>Task board</h2>
            <p>{filteredTasks.length} tasks shown</p>
          </div>

          <div className="tasks-board-controls">
            <input
              type="search"
              aria-label="Search tasks"
              placeholder="Search tasks..."
              value={searchTerm}
              onChange={(event) => setSearchTerm(event.target.value)}
            />

            <select
              aria-label="Filter tasks by status"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            >
              <option value="all">All statuses</option>
              {Object.entries(STATUS_LABELS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {filteredTasks.length === 0 ? (
          <div className="tasks-empty-state">
            <h3>No tasks found</h3>
            <p>
              {tasks.length === 0
                ? "Create your first operational task to get started."
                : "Try changing your search or status filter."}
            </p>
          </div>
        ) : (
          <div className="tasks-list">
            {filteredTasks.map((task) => {
              const taskAssignments =
                assignmentsByTask[task.task_id] || [];

              const activeAssignments = taskAssignments.filter(
                (assignment) => !assignment.removed_at
              );

              const formerAssignments = taskAssignments.filter(
                (assignment) => Boolean(assignment.removed_at)
              );

              const taskStaff = activeStaff.filter(
                (member) =>
                  member.department_id === task.department_id
              );

              const canManageAssignments =
                canAssignStaff || canViewAssignments;

              const isExpanded = expandedTaskId === task.task_id;

              return (
                <article className="tasks-card" key={task.task_id}>
                  <div className="tasks-card-main">
                    <div className="tasks-card-content">
                      <div className="tasks-card-topline">
                        <span className={`tasks-status status-${task.status}`}>
                          {STATUS_LABELS[task.status] || task.status}
                        </span>

                        <span
                          className={`tasks-priority priority-${task.priority}`}
                        >
                          {PRIORITY_LABELS[task.priority] || task.priority}
                        </span>

                        {task.requires_verification && (
                          <span className="tasks-verification-label">
                            Verification required
                          </span>
                        )}
                      </div>

                      <h3>{task.title}</h3>

                      {task.description && (
                        <p className="tasks-card-description">
                          {task.description}
                        </p>
                      )}

                      <div className="tasks-card-meta">
                        <span>{getDepartmentName(task.department_id)}</span>

                        {task.room_id && (
                          <span>Room target: {task.room_id}</span>
                        )}

                        {task.location_id && (
                          <span>Location target: {task.location_id}</span>
                        )}

                        <span>Created {formatDate(task.created_at)}</span>
                      </div>
                    </div>

                    {canManageAssignments && (
                      <button
                        className="tasks-secondary-button"
                        onClick={() => toggleAssignments(task.task_id)}
                      >
                        {isExpanded ? "Hide assignments" : "Assignments"}
                      </button>
                    )}
                  </div>

                  {isExpanded && (
                    <div className="tasks-assignment-panel">
                      <div className="tasks-assignment-heading">
                        <div>
                          <h4>Staff assignments</h4>
                          <p>
                            {activeAssignments.length} active assignment
                            {activeAssignments.length === 1 ? "" : "s"}
                          </p>
                        </div>

                        <button
                          className="tasks-text-button"
                          onClick={() => loadAssignments(task.task_id)}
                          disabled={
                            assignmentLoadingTaskId === task.task_id
                          }
                        >
                          {assignmentLoadingTaskId === task.task_id
                            ? "Loading..."
                            : "Refresh"}
                        </button>
                      </div>

                      {canAssignStaff &&
                        !["completed", "cancelled"].includes(task.status) && (
                          <div className="tasks-assign-form">
                            <select
                              aria-label={`Choose staff for ${task.title}`}
                              value={
                                selectedStaffByTask[task.task_id] || ""
                              }
                              onChange={(event) =>
                                setSelectedStaffByTask((current) => ({
                                  ...current,
                                  [task.task_id]: event.target.value,
                                }))
                              }
                            >
                              <option value="">Select staff member</option>

                              {taskStaff.map((member) => (
                                <option
                                  key={member.staff_id}
                                  value={member.staff_id}
                                >
                                  {member.full_name} · {member.role}
                                </option>
                              ))}
                            </select>

                            <button
                              className="tasks-primary-button"
                              onClick={() => assignStaff(task)}
                              disabled={
                                assigningTaskId === task.task_id ||
                                !selectedStaffByTask[task.task_id]
                              }
                            >
                              {assigningTaskId === task.task_id
                                ? "Assigning..."
                                : "Assign staff"}
                            </button>
                          </div>
                        )}

                      {assignmentLoadingTaskId === task.task_id ? (
                        <p className="tasks-muted-text">
                          Loading assignments...
                        </p>
                      ) : activeAssignments.length === 0 ? (
                        <p className="tasks-muted-text">
                          No active staff assignments yet.
                        </p>
                      ) : (
                        <div className="tasks-assignment-list">
                          {activeAssignments.map((assignment) => {
                            const assignedStaff = staffById[assignment.staff_id];

                            return (
                              <div
                                className="tasks-assignment-row"
                                key={assignment.assignment_id}
                              >
                                <div className="tasks-assignee">
                                  <strong>
                                    {assignedStaff?.full_name ||
                                      assignment.staff_id}
                                  </strong>
                                  <span>
                                    {assignedStaff?.role || "Staff"}
                                  </span>
                                </div>

                                <div className="tasks-assignment-actions">
                                  {assignment.is_lead ? (
                                    <span className="tasks-lead-badge">
                                      Lead
                                    </span>
                                  ) : (
                                    canDesignateLead && (
                                      <button
                                        className="tasks-text-button"
                                        onClick={() =>
                                          designateLead(
                                            task.task_id,
                                            assignment.staff_id,
                                            assignment.assignment_id
                                          )
                                        }
                                        disabled={
                                          changingLeadAssignmentId ===
                                          assignment.assignment_id
                                        }
                                      >
                                        {changingLeadAssignmentId ===
                                        assignment.assignment_id
                                          ? "Updating..."
                                          : "Make lead"}
                                      </button>
                                    )
                                  )}

                                  <span className="tasks-assignment-status">
                                    {assignment.status || "assigned"}
                                  </span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {formerAssignments.length > 0 && (
                        <details className="tasks-assignment-history">
                          <summary>
                            Previous assignments ({formerAssignments.length})
                          </summary>

                          {formerAssignments.map((assignment) => (
                            <div
                              className="tasks-history-row"
                              key={assignment.assignment_id}
                            >
                              <span>
                                {staffById[assignment.staff_id]?.full_name ||
                                  assignment.staff_id}
                              </span>
                              <span>
                                Removed {formatDate(assignment.removed_at)}
                              </span>
                            </div>
                          ))}
                        </details>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
