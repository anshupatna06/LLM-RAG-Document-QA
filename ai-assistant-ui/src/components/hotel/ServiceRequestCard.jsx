
import { useState } from "react";


const ACTIVITY_STATUS_LABELS = {
  pending: "Pending",
  in_progress: "In Progress",
  awaiting_verification: "Awaiting Verification",
  resolved: "Resolved",
  completed: "Completed",
  cancelled: "Cancelled",
};

const formatActivityStatus = (status) => {
  if (!status) return "—";

  return ACTIVITY_STATUS_LABELS[status] || status;
};

const getActivityTitle = (activity) => {
  switch (activity.action) {
    case "created":
      return "Request Received";

    case "submitted_for_verification":
      return "Submitted for Verification";

    case "verification_approved":
      return "Verification Approved";

    case "status_changed": {
      const newStatus = activity.changes?.status?.new;

      if (newStatus === "in_progress") {
        return "Service Started";
      }

      if (newStatus === "awaiting_verification") {
        return "Submitted for Verification";
      }

      if (newStatus === "resolved" || newStatus === "completed") {
        return "Request Completed";
      }

      if (newStatus === "cancelled") {
        return "Request Cancelled";
      }

      return "Status Updated";
    }

    default:
      return activity.description || "Activity Recorded";
  }
};

const getActivityActor = (activity) => {
  if (activity.actor_type === "guest") {
    return "Guest";
  }

  if (activity.actor_type === "staff") {
    return "Staff";
  }

  if (activity.actor_type === "tenant_member") {
    const role = activity.tenant_membership_role;

    if (role) {
      return role
        .toLowerCase()
        .replaceAll("_", " ")
        .replace(/\b\w/g, (char) => char.toUpperCase());
    }

    return "Tenant Member";
  }

  if (activity.actor_type === "system") {
    return "System";
  }

  return "Unknown Actor";
};

const formatActivityTime = (timestamp) => {
  if (!timestamp) return "Time unavailable";

  const date = new Date(timestamp);

  if (Number.isNaN(date.getTime())) {
    return "Time unavailable";
  }

  return date.toLocaleString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
};

export default function ServiceRequestCard({
  request,
  getStatusLabel,
  canStartRequest,
  canSubmitForVerification,
  canVerifyRequest,
  updatingRequestId,
  onAction,
  onLoadActivity,

}) {
  const [isExpanded, setIsExpanded] = useState(false);

  const [activityExpanded, setActivityExpanded] = useState(false);
  const [activities, setActivities] = useState([]);
  const [activityLoading, setActivityLoading] = useState(false);
  const [activityError, setActivityError] = useState(null);

  const isUpdating = updatingRequestId === request.request_id;
  const isBusy = Boolean(updatingRequestId);

  const formatCreatedAt = (value) => {
    if (!value) return request.time || "Unavailable";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
      return request.time || "Unavailable";
    }

    return date.toLocaleString("en-IN", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  };



  const loadActivity = async () => {
    try {
      setActivityError(null);
      setActivityLoading(true);

      const result = await onLoadActivity(request.request_id);

      setActivities(result);

    } catch (error) {
      console.error("Failed to load request activity:", error);

      setActivityError(
        error.message || "Unable to load request activity."
      );

    } finally {
      setActivityLoading(false);
    }
  };

  const toggleActivity = async () => {
    const willExpand = !activityExpanded;

    setActivityExpanded(willExpand);

    if (willExpand) {
      await loadActivity();
    }
  };

  return (
    <div className="request-card">

      {/* REQUEST HEADER */}
      <div className="request-top">

        <span className="request-id">
          {request.request_id}
        </span>

        <span className={`status ${request.status}`}>
          {request.status === "in_progress" && (
            <span className="status-dot"></span>
          )}

          {getStatusLabel(request.status)}
        </span>

      </div>

      {/* REQUEST INFORMATION */}
      <p className="request-label">
        GUEST REQUEST
      </p>

      <h2 className="request-title">
        {request.display_text || request.request}
      </h2>

      <div className="request-room">
        {request.room
          ? `🛏️ Room ${request.room}`
          : `📍 ${request.location || "Location unavailable"}`}
      </div>

      <p className="request-time">
        🕒 Received at {request.time}
      </p>

      {/* EXPAND / COLLAPSE DETAILS */}
      <button
        type="button"
        className="details-toggle-btn"
        aria-expanded={isExpanded}
        aria-controls={`request-details-${request.request_id}`}
        onClick={() => setIsExpanded((prev) => !prev)}
      >
        {isExpanded ? "Hide Details" : "View Details"}

        <span aria-hidden="true">
          {isExpanded ? "⬆️" : "👇"}
        </span>
      </button>

      {/* EXPANDED DETAILS */}
      {isExpanded && (
        <div
          id={`request-details-${request.request_id}`}
          className="request-details"
        >
          <h3>Request Information</h3>

          <div className="request-details-grid">

            <div className="request-detail-item">
              <span className="request-detail-label">
                Category
              </span>

              <span className="request-detail-value">
                {request.category || request.request || "General"}
              </span>
            </div>

            <div className="request-detail-item">
              <span className="request-detail-label">
                Request Type
              </span>

              <span className="request-detail-value">
                {request.request || "Not specified"}
              </span>
            </div>

            <div className="request-detail-item">
              <span className="request-detail-label">
                Quantity
              </span>

              <span className="request-detail-value">
                {request.quantity ?? "Not specified"}
                {request.unit ? ` ${request.unit}` : ""}
              </span>
            </div>

            <div className="request-detail-item">
              <span className="request-detail-label">
                Received At
              </span>

              <span className="request-detail-value">
                {formatCreatedAt(request.created_at)}
              </span>
            </div>

            <div className="request-detail-item full-width">
              <span className="request-detail-label">
                Guest Description
              </span>

              <span className="request-detail-value">
                {request.description ||
                  request.display_text ||
                  "No additional description provided."}
              </span>
            </div>

            {request.location && (
              <div className="request-detail-item full-width">
                <span className="request-detail-label">
                  Location
                </span>

                <span className="request-detail-value">
                  {request.location}
                </span>
              </div>
            )}

          </div>
        </div>
      )}


      {/* ACTIVITY HISTORY TOGGLE */}

      <button
        type="button"
        className="activity-toggle-btn"
        aria-expanded={activityExpanded}
        aria-controls={`request-activity-${request.request_id}`}
        onClick={toggleActivity}
        disabled={activityLoading}
      >
        <span>
          {activityExpanded ? "Hide Activity" : "View Activity"}
        </span>

        <span aria-hidden="true">
          {activityExpanded ? "⌃" : "⌄"}
        </span>
      </button>


      {/* ACTIVITY TIMELINE */}

      {activityExpanded && (
        <div
          id={`request-activity-${request.request_id}`}
          className="request-activity"
        >

          <div className="activity-header">
            <h3>Request Activity</h3>

            <button
              type="button"
              className="activity-refresh-btn"
              disabled={activityLoading}
              onClick={loadActivity}
            >
              {activityLoading ? "Refreshing..." : "Refresh"}
            </button>
          </div>


          {/* LOADING */}

          {activityLoading && (
            <div className="activity-state">
              Loading request history...
            </div>
          )}


          {/* ERROR */}

          {!activityLoading && activityError && (
            <div className="activity-error">
              <p>{activityError}</p>

              <button
                type="button"
                onClick={loadActivity}
              >
                Try Again
              </button>
            </div>
          )}


          {/* EMPTY */}

          {!activityLoading &&
            !activityError &&
            activities.length === 0 && (
              <div className="activity-state">
                No activity has been recorded yet.
              </div>
            )}


          {/* TIMELINE */}

          {!activityLoading &&
            !activityError &&
            activities.length > 0 && (

              <div className="activity-list">

                {activities.map((activity) => {
                  const statusChange = activity.changes?.status;

                  return (
                    <div
                      key={activity.activity_id}
                      className="activity-item"
                    >

                      <div className="activity-marker">
                        <span className="activity-dot"></span>
                      </div>

                      <div className="activity-content">

                        <div className="activity-item-top">

                          <h4>
                            {getActivityTitle(activity)}
                          </h4>

                          <span className="activity-actor">
                            {getActivityActor(activity)}
                          </span>

                        </div>

                        <p className="activity-description">
                          {activity.description}
                        </p>

                        {statusChange && (
                          <div className="activity-status-change">

                            <span>
                              {formatActivityStatus(statusChange.old)}
                            </span>

                            <span aria-hidden="true">→</span>

                            <strong>
                              {formatActivityStatus(statusChange.new)}
                            </strong>

                          </div>
                        )}

                        {activity.reason && (
                          <div className="activity-reason">
                            <strong>Reason:</strong> {activity.reason}
                          </div>
                        )}

                        <span className="activity-timestamp">
                          {formatActivityTime(activity.occurred_at)}
                        </span>

                      </div>

                    </div>
                  );
                })}

              </div>

            )}

        </div>
      )}

      {/* REQUEST ACTIONS */}
      <div className="request-action">

        {/* PENDING -> IN_PROGRESS */}
        {request.status === "pending" &&
          canStartRequest && (
            <button
              type="button"
              className="start-btn"
              disabled={isBusy}
              onClick={() =>
                onAction(request.request_id, "start")
              }
            >
              {isUpdating ? "Starting..." : "Start Service"}
            </button>
          )}

        {/* IN_PROGRESS -> AWAITING_VERIFICATION */}
        {request.status === "in_progress" &&
          canSubmitForVerification && (
            <button
              type="button"
              className="complete-btn"
              disabled={isBusy}
              onClick={() =>
                onAction(
                  request.request_id,
                  "submit-for-verification"
                )
              }
            >
              {isUpdating
                ? "Submitting..."
                : "Submit for Verification"}
            </button>
          )}

        {/* AWAITING_VERIFICATION -> COMPLETED */}
        {request.status === "awaiting_verification" &&
          canVerifyRequest && (
            <button
              type="button"
              className="complete-btn"
              disabled={isBusy}
              onClick={() =>
                onAction(request.request_id, "verify")
              }
            >
              {isUpdating
                ? "Verifying..."
                : "Verify & Complete"}
            </button>
          )}

        {/* VIEW ONLY */}
        {request.status === "awaiting_verification" &&
          !canVerifyRequest && (
            <div className="completed-state">
              Awaiting Verification
            </div>
          )}

        {/* COMPLETED */}
        {request.status === "completed" && (
          <div className="completed-state">
            <span className="completed-check">✓</span>
            Service Completed
          </div>
        )}

        {/* CANCELLED */}
        {request.status === "cancelled" && (
          <div className="completed-state">
            Request Cancelled
          </div>
        )}

      </div>

    </div>
  );
}
