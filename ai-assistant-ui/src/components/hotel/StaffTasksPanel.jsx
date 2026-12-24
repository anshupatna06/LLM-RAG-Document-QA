import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";
const REFRESH_INTERVAL = 45000;

export default function StaffTasksPanel({
  business,
  client,
  association,
}) {
  const [workItems, setWorkItems] = useState([]);
  const [filter, setFilter] = useState("all");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [updatingAssignmentId, setUpdatingAssignmentId] = useState(null);

  const [completionNotes, setCompletionNotes] = useState({});

  const staffName =
    association?.staff_name ||
    association?.full_name ||
    "Staff Workspace";

  const canUpdateAssignments = hasPermission(
    association,
    "work_assignment.update"
  );

  const getAuthenticatedOptions = (method = "GET", body = null) => {
    if (association?.actor_type !== "staff") {
      throw new Error(
        "This workspace is available to staff accounts."
      );
    }


    const options = {
      method,
      credentials: "include",
      headers: getActorHeaders(association),
    };

    if (body !== null) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }

    return options;
  };

  /*
   * FETCH ASSIGNMENTS BELONGING TO THE AUTHENTICATED STAFF MEMBER
   */
  const fetchWorkItems = useCallback(async (showLoader = false) => {
    if (!business || !client || !association) {
      setError("Workspace information is missing.");
      setLoading(false);
      return;
    }

    try {
      if (showLoader) {
        setLoading(true);
      }

      setError(null);

      const response = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/work-assignments/my`,
        getAuthenticatedOptions("GET")
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.success) {
        throw new Error(
          data.detail || "Unable to load your assigned tasks."
        );
      }

      if (!Array.isArray(data.work_items)) {
        throw new Error("Invalid staff work-item response.");
      }

      setWorkItems(data.work_items);
    } catch (err) {
      console.error("Failed to fetch staff assignments:", err);
      setError(err.message || "Unable to load assigned tasks.");
    } finally {
      setLoading(false);
    }
  }, [business, client, association?.actor_type]);

  /*
   * INITIAL LOAD + AUTOMATIC REFRESH
   */
  useEffect(() => {
    fetchWorkItems(true);

    const interval = setInterval(() => {
      fetchWorkItems();
    }, REFRESH_INTERVAL);

    return () => clearInterval(interval);
  }, [fetchWorkItems]);

  /*
   * START OR COMPLETE AN INDIVIDUAL ASSIGNMENT
   */
  const performAssignmentAction = async (
    assignmentId,
    action
  ) => {
    if (updatingAssignmentId || !canUpdateAssignments) {
      return;
    }

    try {
      setError(null);
      setUpdatingAssignmentId(assignmentId);

      const note = completionNotes[assignmentId]?.trim() || "";

      const body =
        action === "complete"
          ? { completion_note: note || null }
          : null;

      const response = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/work-assignments/${assignmentId}/${action}`,
        getAuthenticatedOptions("POST", body)
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.success) {
        throw new Error(
          data.detail || "Unable to update your assignment."
        );
      }

      setCompletionNotes((previous) => ({
        ...previous,
        [assignmentId]: "",
      }));

      // Fetch the authoritative assignment and parent-task states.
      await fetchWorkItems();
    } catch (err) {
      console.error("Assignment action failed:", err);
      setError(err.message);
    } finally {
      setUpdatingAssignmentId(null);
    }
  };

  /*
   * FILTERS AND STATISTICS
   */
  const counts = useMemo(() => ({
    assigned: workItems.filter(
      (item) => item.assignment.status === "assigned"
    ).length,

    inProgress: workItems.filter(
      (item) => item.assignment.status === "in_progress"
    ).length,

    completed: workItems.filter(
      (item) => item.assignment.status === "completed"
    ).length,

    total: workItems.length,
  }), [workItems]);

  const filteredItems = useMemo(() => {
    if (filter === "all") return workItems;

    return workItems.filter(
      (item) => item.assignment.status === filter
    );
  }, [workItems, filter]);

  const getStatusLabel = (status) => {
    const labels = {
      open: "Open",
      assigned: "Assigned",
      in_progress: "In Progress",
      awaiting_verification: "Awaiting Verification",
      completed: "Completed",
      cancelled: "Cancelled",
    };

    return labels[status] || status;
  };

  const getTargetLabel = (task) => {
    if (task.room_number) {
      return `Room ${task.room_number}`;
    }

    if (task.room_id) {
      return "Room-based task";
    }

    if (task.location_name) {
      return task.location_name;
    }

    if (task.location_id) {
      return "Location-based task";
    }

    return "General task";
  };

  const getPriorityLabel = (priority) => {
    if (!priority) return "Normal";

    return priority.charAt(0).toUpperCase() + priority.slice(1);
  };

  const formatDate = (value) => {
    if (!value) return "Not available";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) return "Not available";

    return date.toLocaleString();
  };

  /*
   * UI
   */
  return (
    <div className="requests-page staff-workspace">

      {/* HEADER */}
      <div className="requests-header">
        <div className="requests-title">
          <p className="dashboard-label">
            STAFF OPERATIONS
          </p>

          <h1>My Tasks</h1>

          <p>
            View your assignments and update your work progress.
          </p>
        </div>

        <div className="header-actions">
          <div className="hotel-brand">
            <div className="hotel-brand-icon">
              {client?.charAt(0).toUpperCase() || "H"}
            </div>

            <div className="hotel-brand-content">
              <span className="hotel-brand-name">
                {(client || "HOTEL").toUpperCase()}
              </span>

              <span className="hotel-brand-subtitle">
                {staffName}
              </span>
            </div>
          </div>

          <div className="live-indicator">
            <span className="live-dot"></span>
            Live Updates
          </div>
        </div>
      </div>

      {/* STATISTICS */}
      <div className="stats-grid">
        <div className="stats-card">
          <h2>{counts.assigned}</h2>
          <p>Assigned</p>
        </div>

        <div className="stats-card">
          <h2>{counts.inProgress}</h2>
          <p>In Progress</p>
        </div>

        <div className="stats-card">
          <h2>{counts.completed}</h2>
          <p>Completed</p>
        </div>

        <div className="stats-card">
          <h2>{counts.total}</h2>
          <p>Total Assignments</p>
        </div>
      </div>

      {/* FILTERS */}
      <div className="filter-row">
        {[
          { value: "all", label: "All Tasks" },
          { value: "assigned", label: "Assigned" },
          { value: "in_progress", label: "In Progress" },
          { value: "completed", label: "Completed" },
        ].map((item) => (
          <button
            key={item.value}
            className={filter === item.value ? "active-filter" : ""}
            onClick={() => setFilter(item.value)}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* ERROR */}
      {error && (
        <div className="dashboard-error">
          {error}
        </div>
      )}

      {/* LOADING */}
      {loading && (
        <div className="dashboard-state">
          Loading your assignments...
        </div>
      )}

      {/* TASK CARDS */}
      {!loading && !error && (
        <div className="requests-grid">

          {filteredItems.map(({ assignment, task }) => {
            const isUpdating =
              updatingAssignmentId === assignment.assignment_id;

            const isTaskTerminal = [
              "awaiting_verification",
              "completed",
              "cancelled",
            ].includes(task.status);

            const canStart =
              assignment.status === "assigned" &&
              !isTaskTerminal;

            const canComplete =
              assignment.status === "in_progress" &&
              !isTaskTerminal;

            return (
              <div
                key={assignment.assignment_id}
                className="request-card staff-task-card"
              >

                {/* TOP */}
                <div className="request-top">
                  <span className="request-id">
                    Task #{task.task_id?.slice(0, 8)}
                  </span>

                  <span className={`status ${assignment.status}`}>
                    {getStatusLabel(assignment.status)}
                  </span>
                </div>

                {/* TASK DETAILS */}
                <p className="request-label">
                  OPERATIONAL TASK
                </p>

                <h2 className="request-title">
                  {task.title}
                </h2>

                {task.description && (
                  <p className="staff-task-description">
                    {task.description}
                  </p>
                )}

                <div className="request-room">
                  📍 {getTargetLabel(task)}
                </div>

                <div className="staff-task-meta">
                  <span>
                    Priority: <strong>{getPriorityLabel(task.priority)}</strong>
                  </span>

                  {assignment.is_lead && (
                    <span className="staff-lead-badge">
                      Team Lead
                    </span>
                  )}
                </div>

                <div className="staff-task-meta">
                  <span>
                    Parent task:{" "}
                    <strong>
                      {getStatusLabel(task.status)}
                    </strong>
                  </span>

                  {task.requires_verification && (
                    <span>Supervisor verification required</span>
                  )}
                </div>

                <p className="request-time">
                  Assigned: {formatDate(assignment.assigned_at)}
                </p>

                {/* ACTIONS */}
                <div className="request-action">

                  {canStart && canUpdateAssignments && (
                    <button
                      className="start-btn"
                      disabled={isUpdating}
                      onClick={() =>
                        performAssignmentAction(
                          assignment.assignment_id,
                          "start"
                        )
                      }
                    >
                      {isUpdating ? "Starting..." : "Start Work"}
                    </button>
                  )}

                  {canComplete && canUpdateAssignments && (
                    <>
                      <textarea
                        className="staff-completion-note"
                        rows={2}
                        placeholder="Optional completion note..."
                        value={
                          completionNotes[assignment.assignment_id] || ""
                        }
                        onChange={(event) =>
                          setCompletionNotes((previous) => ({
                            ...previous,
                            [assignment.assignment_id]: event.target.value,
                          }))
                        }
                      />

                      <button
                        className="complete-btn"
                        disabled={isUpdating}
                        onClick={() =>
                          performAssignmentAction(
                            assignment.assignment_id,
                            "complete"
                          )
                        }
                      >
                        {isUpdating ? "Completing..." : "Complete Work"}
                      </button>
                    </>
                  )}

                  {assignment.status === "completed" && (
                    <div className="completed-state">
                      <span className="completed-check">✓</span>
                      Your Assignment Is Completed
                    </div>
                  )}

                  {task.status === "awaiting_verification" && (
                    <div className="completed-state">
                      Submitted for supervisor verification
                    </div>
                  )}

                  {task.status === "completed" && (
                    <div className="completed-state">
                      Parent Task Completed
                    </div>
                  )}

                  {task.status === "cancelled" && (
                    <div className="completed-state">
                      Parent Task Cancelled
                    </div>
                  )}

                  {!canUpdateAssignments &&
                    assignment.status !== "completed" && (
                      <div className="completed-state">
                        You have view-only access to this assignment.
                      </div>
                    )}

                </div>
              </div>
            );
          })}

          {filteredItems.length === 0 && (
            <div className="dashboard-state">
              No assignments found for this filter.
            </div>
          )}

        </div>
      )}
    </div>
  );
}
