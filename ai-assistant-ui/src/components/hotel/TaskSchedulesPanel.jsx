import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./TaskSchedulesPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

const FREQUENCIES = [
  { value: "daily", label: "Daily" },
  { value: "weekly", label: "Weekly" },
  { value: "monthly", label: "Monthly" },
  { value: "custom_interval", label: "Custom interval" },
];

const WEEKDAYS = [
  { value: "monday", label: "Mon" },
  { value: "tuesday", label: "Tue" },
  { value: "wednesday", label: "Wed" },
  { value: "thursday", label: "Thu" },
  { value: "friday", label: "Fri" },
  { value: "saturday", label: "Sat" },
  { value: "sunday", label: "Sun" },
];

const PRIORITIES = [
  { value: "low", label: "Low" },
  { value: "normal", label: "Normal" },
  { value: "high", label: "High" },
  { value: "urgent", label: "Urgent" },
];

function enumValue(value) {
  if (value && typeof value === "object" && "value" in value) {
    return value.value;
  }
  return value ?? "";
}

function humanize(value) {
  return String(enumValue(value) || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function localDateString(date = new Date()) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function formatDate(value) {
  if (!value) return "Not set";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";
  return date.toLocaleDateString([], {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function formatDateTime(value, timezone) {
  if (!value) return "No future run scheduled";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";

  try {
    return new Intl.DateTimeFormat([], {
      day: "numeric",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      timeZone: timezone || undefined,
      timeZoneName: "short",
    }).format(date);
  } catch {
    return date.toLocaleString([], {
      day: "numeric",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }
}

function formatTime(value) {
  if (!value) return "Not set";
  return String(value).slice(0, 5);
}

function formatRecurrence(schedule) {
  const frequency = enumValue(schedule.frequency);
  if (frequency === "daily") return "Every day";
  if (frequency === "weekly") {
    const days = Array.isArray(schedule.days_of_week)
      ? schedule.days_of_week.map((day) => humanize(day)).join(", ")
      : "Selected weekdays";
    return days ? `Every week · ${days}` : "Every week";
  }
  if (frequency === "monthly") {
    return `Monthly · Day ${schedule.day_of_month ?? "—"}`;
  }
  if (frequency === "custom_interval") {
    return `Every ${schedule.interval_value ?? "—"} day(s)`;
  }
  return humanize(frequency) || "Schedule rule unavailable";
}

function getRoomLabel(room) {
  const number = room?.room_number ?? room?.name ?? room?.room_id;
  const floor = room?.floor != null ? ` · Floor ${room.floor}` : "";
  return `Room ${number}${floor}`;
}

function buildErrorMessage(detail, fallback) {
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const field = Array.isArray(item?.loc)
          ? item.loc.filter((part) => part !== "body").join(" → ")
          : "";
        const message = item?.msg || "Invalid value";
        return field ? `${field}: ${message}` : message;
      })
      .filter(Boolean);
    return messages.length ? messages.join(" · ") : fallback;
  }
  return typeof detail === "string" && detail.trim() ? detail : fallback;
}

async function readResponse(response, fallback) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(buildErrorMessage(data.detail, fallback));
  }
  return data;
}

function ScheduleStatusBadge({ active }) {
  return (
    <span
      className={`ts-status-badge ${active ? "is-active" : "is-inactive"}`}
    >
      <span className="ts-status-dot" />
      {active ? "Active" : "Inactive"}
    </span>
  );
}

function ScheduleCard({
  schedule,
  departmentName,
  targetLabel,
  canEdit,
  canActivate,
  canDeactivate,
  busy,
  onOpen,
  onEdit,
  onLifecycle,
}) {
  const action = schedule.is_active ? "deactivate" : "activate";
  const canChangeLifecycle = schedule.is_active ? canDeactivate : canActivate;

  return (
    <article className="ts-schedule-card">
      <div className="ts-card-accent" />
      <div className="ts-card-content">
        <div className="ts-card-topline">
          <span className="ts-frequency-label">
            <span className="ts-frequency-icon" aria-hidden="true">↻</span>
            {humanize(schedule.frequency)}
          </span>
          <ScheduleStatusBadge active={schedule.is_active} />
        </div>

        <button
          type="button"
          className="ts-card-title-button"
          onClick={() => onOpen(schedule)}
        >
          <h3>{schedule.name}</h3>
          <span aria-hidden="true">↗</span>
        </button>
        <p className="ts-card-description">
          {schedule.description || "No additional description has been added."}
        </p>

        <div className="ts-card-meta-grid">
          <div className="ts-card-meta-item">
            <span className="ts-meta-icon" aria-hidden="true">▦</span>
            <div>
              <span className="ts-meta-label">Department</span>
              <strong>{departmentName || "Department unavailable"}</strong>
            </div>
          </div>
          <div className="ts-card-meta-item">
            <span className="ts-meta-icon" aria-hidden="true">⌖</span>
            <div>
              <span className="ts-meta-label">Target</span>
              <strong>{targetLabel}</strong>
            </div>
          </div>
        </div>

        <div className="ts-next-run">
          <div>
            <span className="ts-meta-label">Next scheduled run</span>
            <strong>{formatDateTime(schedule.next_run_at, schedule.timezone)}</strong>
          </div>
          <span className="ts-next-run-clock" aria-hidden="true">◷</span>
        </div>

        <div className="ts-card-footer">
          <div className="ts-card-tags">
            <span className={`ts-priority-tag ts-priority-${enumValue(schedule.priority)}`}>
              {humanize(schedule.priority)} priority
            </span>
            {schedule.requires_verification && (
              <span className="ts-verification-tag">Verification</span>
            )}
          </div>
          {(canEdit || canChangeLifecycle) && (
            <div className="ts-card-actions">
              {canEdit && (
                <button type="button" className="ts-quiet-button" onClick={() => onEdit(schedule)} disabled={busy}>
                  Edit
                </button>
              )}
              {canChangeLifecycle && (
                <button
                  type="button"
                  className={action === "activate" ? "ts-activate-button" : "ts-deactivate-button"}
                  onClick={() => onLifecycle(schedule, action)}
                  disabled={busy}
                >
                  {busy ? "Updating…" : action === "activate" ? "Activate" : "Deactivate"}
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

function ScheduleFormDrawer({
  mode,
  schedule,
  departments,
  rooms,
  locations,
  canUpdate,
  canReschedule,
  canViewRooms,
  canViewLocations,
  saving,
  error,
  onClose,
  onSubmit,
  onClearError,
}) {
  const isEdit = mode === "edit";
  const browserTimezone = (() => {
    try {
      return Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Kolkata";
    } catch {
      return "Asia/Kolkata";
    }
  })();

  const [name, setName] = useState(schedule?.name ?? "");
  const [description, setDescription] = useState(schedule?.description ?? "");
  const [departmentId, setDepartmentId] = useState(schedule?.department_id ?? "");
  const [targetType, setTargetType] = useState(
    schedule?.room_id ? "room" : schedule?.location_id ? "location" : "none"
  );
  const [targetId, setTargetId] = useState(schedule?.room_id ?? schedule?.location_id ?? "");
  const [priority, setPriority] = useState(enumValue(schedule?.priority) || "normal");
  const [requiresVerification, setRequiresVerification] = useState(
    Boolean(schedule?.requires_verification)
  );

  const [frequency, setFrequency] = useState(enumValue(schedule?.frequency) || "daily");
  const [intervalValue, setIntervalValue] = useState(
    schedule?.interval_value == null ? "2" : String(schedule.interval_value)
  );
  const [daysOfWeek, setDaysOfWeek] = useState(
    Array.isArray(schedule?.days_of_week)
      ? schedule.days_of_week.map(enumValue)
      : []
  );
  const [dayOfMonth, setDayOfMonth] = useState(
    schedule?.day_of_month == null ? "1" : String(schedule.day_of_month)
  );
  const [runAt, setRunAt] = useState(formatTime(schedule?.run_at) === "Not set" ? "09:00" : formatTime(schedule?.run_at));
  const [timezone, setTimezone] = useState(schedule?.timezone ?? browserTimezone);
  const [startDate, setStartDate] = useState(schedule?.start_date ?? localDateString());
  const [endDate, setEndDate] = useState(schedule?.end_date ?? "");
  const [fieldErrors, setFieldErrors] = useState({});

  const basicDisabled = saving || (isEdit && !canUpdate);
  const recurrenceDisabled = saving || (isEdit && !canReschedule);

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  const toggleWeekday = (day) => {
    setDaysOfWeek((current) =>
      current.includes(day)
        ? current.filter((item) => item !== day)
        : WEEKDAYS.map((item) => item.value).filter((item) =>
            item === day || current.includes(item)
          )
    );
    onClearError();
  };

  const normalizedTargetId = targetType === "none" ? null : targetId || null;

  const currentValues = useMemo(() => {
    if (!schedule) return null;
    return {
      name: schedule.name ?? "",
      description: schedule.description ?? null,
      department_id: schedule.department_id ?? "",
      room_id: schedule.room_id ?? null,
      location_id: schedule.location_id ?? null,
      priority: enumValue(schedule.priority),
      requires_verification: Boolean(schedule.requires_verification),
      frequency: enumValue(schedule.frequency),
      interval_value: schedule.interval_value ?? null,
      days_of_week: Array.isArray(schedule.days_of_week)
        ? schedule.days_of_week.map(enumValue)
        : [],
      day_of_month: schedule.day_of_month ?? null,
      run_at: formatTime(schedule.run_at),
      timezone: schedule.timezone ?? "",
      start_date: schedule.start_date ?? "",
      end_date: schedule.end_date ?? null,
    };
  }, [schedule]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (saving) return;

    const nextErrors = {};
    const normalizedName = name.trim();
    const normalizedDescription = description.trim() || null;

    if (!normalizedName) nextErrors.name = "Enter a schedule name.";
    if (!departmentId) nextErrors.department_id = "Select a department.";
    if (!timezone.trim()) nextErrors.timezone = "Enter an IANA timezone.";
    if (!runAt) nextErrors.run_at = "Choose a local run time.";
    if (!startDate) nextErrors.start_date = "Choose a start date.";
    if (endDate && startDate && endDate < startDate) {
      nextErrors.end_date = "End date cannot be earlier than start date.";
    }
    if (targetType !== "none" && !normalizedTargetId) {
      nextErrors.target = "Select a target or choose no target.";
    }
    if (frequency === "weekly" && daysOfWeek.length === 0) {
      nextErrors.days_of_week = "Select at least one weekday.";
    }
    if (frequency === "monthly") {
      const day = Number(dayOfMonth);
      if (!Number.isInteger(day) || day < 1 || day > 31) {
        nextErrors.day_of_month = "Choose a day between 1 and 31.";
      }
    }
    if (frequency === "custom_interval") {
      const interval = Number(intervalValue);
      if (!Number.isInteger(interval) || interval < 1) {
        nextErrors.interval_value = "Enter an interval of at least one day.";
      }
    }

    setFieldErrors(nextErrors);
    if (Object.keys(nextErrors).length) return;

    if (!isEdit) {
      await onSubmit({
        name: normalizedName,
        description: normalizedDescription,
        department_id: departmentId,
        room_id: targetType === "room" ? normalizedTargetId : null,
        location_id: targetType === "location" ? normalizedTargetId : null,
        priority,
        requires_verification: requiresVerification,
        frequency,
        interval_value: frequency === "custom_interval" ? Number(intervalValue) : null,
        days_of_week: frequency === "weekly" ? daysOfWeek : [],
        day_of_month: frequency === "monthly" ? Number(dayOfMonth) : null,
        run_at: `${runAt}:00`,
        timezone: timezone.trim(),
        start_date: startDate,
        end_date: endDate || null,
      });
      return;
    }

    const payload = {};
    if (canUpdate) {
      if (normalizedName !== currentValues.name) payload.name = normalizedName;
      if (normalizedDescription !== currentValues.description) payload.description = normalizedDescription;
      if (departmentId !== currentValues.department_id) payload.department_id = departmentId;
      if (priority !== currentValues.priority) payload.priority = priority;
      if (requiresVerification !== currentValues.requires_verification) {
        payload.requires_verification = requiresVerification;
      }

      const nextRoomId = targetType === "room" ? normalizedTargetId : null;
      const nextLocationId = targetType === "location" ? normalizedTargetId : null;
      if (nextRoomId !== currentValues.room_id) payload.room_id = nextRoomId;
      if (nextLocationId !== currentValues.location_id) payload.location_id = nextLocationId;
    }

    const recurrenceChanged = canReschedule && (
      frequency !== currentValues.frequency ||
      (frequency === "custom_interval" ? Number(intervalValue) : null) !== currentValues.interval_value ||
      JSON.stringify(frequency === "weekly" ? daysOfWeek : []) !== JSON.stringify(currentValues.days_of_week) ||
      (frequency === "monthly" ? Number(dayOfMonth) : null) !== currentValues.day_of_month ||
      runAt !== currentValues.run_at ||
      timezone.trim() !== currentValues.timezone ||
      startDate !== currentValues.start_date ||
      (endDate || null) !== currentValues.end_date
    );

    if (recurrenceChanged) {
      // Send a complete, internally consistent recurrence configuration.
      // In particular, days_of_week must be [] rather than null when not weekly.
      payload.frequency = frequency;
      payload.interval_value = frequency === "custom_interval" ? Number(intervalValue) : null;
      payload.days_of_week = frequency === "weekly" ? daysOfWeek : [];
      payload.day_of_month = frequency === "monthly" ? Number(dayOfMonth) : null;
      payload.run_at = `${runAt}:00`;
      payload.timezone = timezone.trim();
      payload.start_date = startDate;
      payload.end_date = endDate || null;
    }

    if (Object.keys(payload).length === 0) return;
    await onSubmit(payload);
  };

  const targetOptions = targetType === "room"
    ? rooms.filter((room) => {
        const status = enumValue(room.availability_status);
        return room.is_active !== false && status !== "out_of_order";
      })
    : locations.filter((location) => location.is_active);

  const targetCanBeSelected = targetType === "room"
    ? canViewRooms
    : targetType === "location"
      ? canViewLocations
      : true;
  const hasCurrentTargetOption = targetOptions.some((item) =>
    (targetType === "room" ? item.room_id : item.location_id) === targetId
  );

  return (
    <div className="ts-overlay" onMouseDown={(event) => {
      if (event.target === event.currentTarget && !saving) onClose();
    }}>
      <aside className="ts-form-drawer" role="dialog" aria-modal="true" aria-labelledby="ts-form-title">
        <header className="ts-drawer-header">
          <div>
            <p className="ts-eyebrow">SCHEDULE CONFIGURATION</p>
            <h2 id="ts-form-title">{isEdit ? "Edit task schedule" : "Create task schedule"}</h2>
            <p>{isEdit ? "Update schedule details or recurrence settings." : "Define the task, its target, and when it should recur."}</p>
          </div>
          <button type="button" className="ts-close-button" onClick={onClose} disabled={saving} aria-label="Close schedule form">×</button>
        </header>

        <form className="ts-form-body" onSubmit={handleSubmit} noValidate>
          {error && <div className="ts-inline-error" role="alert">{error}</div>}

          <section className="ts-form-section">
            <div className="ts-section-heading">
              <span className="ts-section-number">01</span>
              <div><h3>Task details</h3><p>Describe the recurring operational task.</p></div>
              {isEdit && !canUpdate && <span className="ts-readonly-pill">View only</span>}
            </div>
            <fieldset className="ts-fieldset" disabled={basicDisabled}>
              <label className="ts-field ts-field-full">
                <span>Schedule name <i>*</i></span>
                <input value={name} onChange={(event) => { setName(event.target.value); setFieldErrors((current) => ({ ...current, name: "" })); onClearError(); }} placeholder="e.g. Daily room inspection" maxLength={120} />
                {fieldErrors.name && <small className="ts-field-error">{fieldErrors.name}</small>}
              </label>
              <label className="ts-field ts-field-full">
                <span>Description <em>Optional</em></span>
                <textarea value={description} onChange={(event) => { setDescription(event.target.value); onClearError(); }} rows={3} maxLength={1000} placeholder="Add instructions or context for the team..." />
                <small>Leave empty to remove an existing description.</small>
              </label>
              <div className="ts-field-grid">
                <label className="ts-field">
                  <span>Department <i>*</i></span>
                  <select value={departmentId} onChange={(event) => { setDepartmentId(event.target.value); setFieldErrors((current) => ({ ...current, department_id: "" })); onClearError(); }}>
                    <option value="">Select department</option>
                    {departments.filter((item) => item.is_active !== false).map((item) => <option key={item.department_id} value={item.department_id}>{item.name}</option>)}
                  </select>
                  {fieldErrors.department_id && <small className="ts-field-error">{fieldErrors.department_id}</small>}
                  {departments.length === 0 && <small>No department options are available in this workspace.</small>}
                </label>
                <label className="ts-field">
                  <span>Priority</span>
                  <select value={priority} onChange={(event) => setPriority(event.target.value)}>
                    {PRIORITIES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
                  </select>
                </label>
              </div>
              <div className="ts-field-grid">
                <label className="ts-field">
                  <span>Target type</span>
                  <select value={targetType} onChange={(event) => { setTargetType(event.target.value); setTargetId(""); setFieldErrors((current) => ({ ...current, target: "" })); }}>
                    <option value="none">Department only</option>
                    {(canViewRooms || (isEdit && targetType === "room")) && <option value="room">Room{!canViewRooms ? " (current target)" : ""}</option>}
                    {(canViewLocations || (isEdit && targetType === "location")) && <option value="location">Location{!canViewLocations ? " (current target)" : ""}</option>}
                  </select>
                </label>
                {targetType !== "none" && (
                  <label className="ts-field">
                    <span>{targetType === "room" ? "Room" : "Location"} <i>*</i></span>
                    <select value={targetId} onChange={(event) => { setTargetId(event.target.value); setFieldErrors((current) => ({ ...current, target: "" })); }} disabled={!targetCanBeSelected}>
                      <option value="">Select {targetType}</option>
                      {isEdit && targetId && !hasCurrentTargetOption && (
                        <option value={targetId}>Current target · details unavailable</option>
                      )}
                      {targetOptions.map((item) => (
                        <option key={targetType === "room" ? item.room_id : item.location_id} value={targetType === "room" ? item.room_id : item.location_id}>
                          {targetType === "room" ? getRoomLabel(item) : `${item.name} · ${humanize(item.location_type)}`}
                        </option>
                      ))}
                    </select>
                    {fieldErrors.target && <small className="ts-field-error">{fieldErrors.target}</small>}
                    {targetOptions.length === 0 && <small>No eligible {targetType} options are available.</small>}
                  </label>
                )}
              </div>
              <label className="ts-checkbox-field">
                <input type="checkbox" checked={requiresVerification} onChange={(event) => setRequiresVerification(event.target.checked)} />
                <span><strong>Require verification</strong><small>Generated tasks must be verified before they are considered complete.</small></span>
              </label>
            </fieldset>
          </section>

          <section className="ts-form-section">
            <div className="ts-section-heading">
              <span className="ts-section-number">02</span>
              <div><h3>Recurrence</h3><p>Choose the repeat rule and its schedule window.</p></div>
              {isEdit && !canReschedule && <span className="ts-readonly-pill">View only</span>}
            </div>
            <fieldset className="ts-fieldset" disabled={recurrenceDisabled}>
              <div className="ts-field-grid">
                <label className="ts-field">
                  <span>Frequency <i>*</i></span>
                  <select value={frequency} onChange={(event) => { setFrequency(event.target.value); onClearError(); }}>
                    {FREQUENCIES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
                  </select>
                </label>
                <label className="ts-field">
                  <span>Run at <i>*</i></span>
                  <input type="time" value={runAt} onChange={(event) => { setRunAt(event.target.value); onClearError(); }} />
                  {fieldErrors.run_at && <small className="ts-field-error">{fieldErrors.run_at}</small>}
                </label>
              </div>

              {frequency === "weekly" && (
                <div className="ts-field ts-field-full">
                  <span>Repeat on <i>*</i></span>
                  <div className="ts-weekday-picker">
                    {WEEKDAYS.map((day) => (
                      <button key={day.value} type="button" className={daysOfWeek.includes(day.value) ? "is-selected" : ""} onClick={() => toggleWeekday(day.value)} aria-pressed={daysOfWeek.includes(day.value)}>{day.label}</button>
                    ))}
                  </div>
                  {fieldErrors.days_of_week && <small className="ts-field-error">{fieldErrors.days_of_week}</small>}
                </div>
              )}

              {frequency === "monthly" && (
                <label className="ts-field ts-field-full">
                  <span>Day of month <i>*</i></span>
                  <input type="number" min="1" max="31" value={dayOfMonth} onChange={(event) => { setDayOfMonth(event.target.value); onClearError(); }} />
                  {fieldErrors.day_of_month && <small className="ts-field-error">{fieldErrors.day_of_month}</small>}
                  <small>Months without this calendar day will not produce an occurrence on that month.</small>
                </label>
              )}

              {frequency === "custom_interval" && (
                <label className="ts-field ts-field-full">
                  <span>Repeat every (days) <i>*</i></span>
                  <input type="number" min="1" step="1" value={intervalValue} onChange={(event) => { setIntervalValue(event.target.value); onClearError(); }} />
                  {fieldErrors.interval_value && <small className="ts-field-error">{fieldErrors.interval_value}</small>}
                </label>
              )}

              <div className="ts-field-grid">
                <label className="ts-field">
                  <span>Start date <i>*</i></span>
                  <input type="date" value={startDate} onChange={(event) => { setStartDate(event.target.value); onClearError(); }} />
                  {fieldErrors.start_date && <small className="ts-field-error">{fieldErrors.start_date}</small>}
                </label>
                <label className="ts-field">
                  <span>End date <em>Optional</em></span>
                  <input type="date" value={endDate} min={startDate || undefined} onChange={(event) => { setEndDate(event.target.value); onClearError(); }} />
                  {fieldErrors.end_date && <small className="ts-field-error">{fieldErrors.end_date}</small>}
                </label>
              </div>
              <label className="ts-field ts-field-full">
                <span>Timezone <i>*</i></span>
                <input value={timezone} onChange={(event) => { setTimezone(event.target.value); onClearError(); }} placeholder="Asia/Kolkata" autoComplete="off" />
                {fieldErrors.timezone && <small className="ts-field-error">{fieldErrors.timezone}</small>}
                <small>Use a valid IANA timezone identifier. The run time is interpreted in this timezone.</small>
              </label>
              <div className="ts-recurrence-hint">
                <span aria-hidden="true">ⓘ</span>
                <p>The server calculates the next occurrence using this recurrence rule and timezone. Daylight-saving and date-range validation are handled by the scheduling service.</p>
              </div>
            </fieldset>
          </section>

          {isEdit && (!canUpdate || !canReschedule) && (
            <div className="ts-permission-note">
              You can only change the sections permitted by your active workspace. The other section is read-only.
            </div>
          )}

          <footer className="ts-form-footer">
            <button type="button" className="ts-secondary-button" onClick={onClose} disabled={saving}>Cancel</button>
            <button type="submit" className="ts-primary-button" disabled={saving || (isEdit && !canUpdate && !canReschedule)}>
              {saving ? "Saving schedule…" : isEdit ? "Save changes" : "Create schedule"}
            </button>
          </footer>
        </form>
      </aside>
    </div>
  );
}

function ScheduleDetailsDrawer({
  schedule,
  departmentName,
  targetLabel,
  onClose,
  onEdit,
  canEdit,
}) {
  if (!schedule) return null;
  return (
    <div className="ts-overlay" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <aside className="ts-details-drawer" role="dialog" aria-modal="true" aria-labelledby="ts-details-title">
        <header className="ts-drawer-header">
          <div>
            <p className="ts-eyebrow">TASK SCHEDULE DETAILS</p>
            <h2 id="ts-details-title">{schedule.name}</h2>
            <p>Configuration, recurrence, and execution timing.</p>
          </div>
          <button type="button" className="ts-close-button" onClick={onClose} aria-label="Close schedule details">×</button>
        </header>
        <div className="ts-details-content">
          <div className="ts-details-status-row">
            <ScheduleStatusBadge active={schedule.is_active} />
            <span className={`ts-priority-tag ts-priority-${enumValue(schedule.priority)}`}>{humanize(schedule.priority)} priority</span>
            {schedule.requires_verification && <span className="ts-verification-tag">Verification required</span>}
          </div>

          <section className="ts-detail-section">
            <h3>Task information</h3>
            <DetailRow label="Department" value={departmentName || "Unavailable"} />
            <DetailRow label="Target" value={targetLabel} />
            <DetailRow label="Description" value={schedule.description || "No description"} />
            <DetailRow label="Schedule ID" value={schedule.schedule_id} mono />
          </section>

          <section className="ts-detail-section">
            <h3>Recurrence configuration</h3>
            <DetailRow label="Frequency" value={humanize(schedule.frequency)} />
            <DetailRow label="Rule" value={formatRecurrence(schedule)} />
            <DetailRow label="Local run time" value={formatTime(schedule.run_at)} />
            <DetailRow label="Timezone" value={schedule.timezone} mono />
            <DetailRow label="Start date" value={formatDate(schedule.start_date)} />
            <DetailRow label="End date" value={schedule.end_date ? formatDate(schedule.end_date) : "No end date"} />
          </section>

          <section className="ts-next-run-panel">
            <span className="ts-meta-label">NEXT SCHEDULED RUN</span>
            <strong>{formatDateTime(schedule.next_run_at, schedule.timezone)}</strong>
            <small>Displayed in {schedule.timezone || "the browser timezone"}</small>
          </section>

          <section className="ts-detail-section">
            <h3>Record history</h3>
            <DetailRow label="Created" value={formatDateTime(schedule.created_at)} />
            <DetailRow label="Last updated" value={formatDateTime(schedule.updated_at)} />
          </section>

          {canEdit && <button type="button" className="ts-primary-button ts-details-edit" onClick={() => onEdit(schedule)}>Edit schedule</button>}
        </div>
      </aside>
    </div>
  );
}

function DetailRow({ label, value, mono = false }) {
  return (
    <div className="ts-detail-row">
      <span>{label}</span>
      <strong className={mono ? "is-mono" : ""}>{value || "—"}</strong>
    </div>
  );
}

function LifecycleDialog({ target, saving, error, onClose, onConfirm }) {
  if (!target) return null;
  const activating = target.action === "activate";
  return (
    <div className="ts-confirm-overlay" onMouseDown={(event) => {
      if (event.target === event.currentTarget && !saving) onClose();
    }}>
      <section className="ts-confirm-dialog" role="alertdialog" aria-modal="true" aria-labelledby="ts-confirm-title">
        <div className={activating ? "ts-confirm-symbol is-activate" : "ts-confirm-symbol is-deactivate"}>{activating ? "↗" : "!"}</div>
        <p className="ts-eyebrow">SCHEDULE LIFECYCLE</p>
        <h2 id="ts-confirm-title">{activating ? "Activate schedule?" : "Deactivate schedule?"}</h2>
        <p>{activating ? "This schedule will become active again. Its next future run will be recalculated from the recurrence configuration." : "This schedule will stop generating future task occurrences until it is activated again."}</p>
        <strong className="ts-confirm-target">{target.name}</strong>
        {error && <div className="ts-inline-error" role="alert">{error}</div>}
        <div className="ts-confirm-actions">
          <button type="button" className="ts-secondary-button" onClick={onClose} disabled={saving}>Keep schedule</button>
          <button type="button" className={activating ? "ts-primary-button" : "ts-danger-button"} onClick={onConfirm} disabled={saving}>{saving ? "Updating…" : activating ? "Activate schedule" : "Deactivate schedule"}</button>
        </div>
      </section>
    </div>
  );
}

function ScheduleSkeleton() {
  return (
    <div className="ts-skeleton-card" aria-hidden="true">
      <div className="ts-skeleton-line short" />
      <div className="ts-skeleton-line title" />
      <div className="ts-skeleton-line" />
      <div className="ts-skeleton-line medium" />
      <div className="ts-skeleton-block" />
    </div>
  );
}

export default function TaskSchedulesPanel({ association }) {
  const business = association?.business_id;
  const client = association?.client_id;

  const canView = hasPermission(association, "task_schedule.view");
  const canCreate = hasPermission(association, "task_schedule.create");
  const canUpdate = hasPermission(association, "task_schedule.update");
  const canReschedule = hasPermission(association, "task_schedule.reschedule");
  const canActivate = hasPermission(association, "task_schedule.activate");
  const canDeactivate = hasPermission(association, "task_schedule.deactivate");

  const canViewDepartments = hasPermission(association, "department.view");
  const canViewRooms = hasPermission(association, "room.view");
  const canViewLocations = hasPermission(association, "location.view");

  const [schedules, setSchedules] = useState([]);
  const [departments, setDepartments] = useState([]);
  const [rooms, setRooms] = useState([]);
  const [locations, setLocations] = useState([]);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [directoryNotice, setDirectoryNotice] = useState(null);
  const [notice, setNotice] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [frequencyFilter, setFrequencyFilter] = useState("all");
  const [departmentFilter, setDepartmentFilter] = useState("all");

  const [formMode, setFormMode] = useState(null);
  const [editingSchedule, setEditingSchedule] = useState(null);
  const [savingForm, setSavingForm] = useState(false);
  const [formError, setFormError] = useState(null);

  const [selectedSchedule, setSelectedSchedule] = useState(null);
  const [lifecycleTarget, setLifecycleTarget] = useState(null);
  const [lifecycleError, setLifecycleError] = useState(null);
  const [updatingScheduleId, setUpdatingScheduleId] = useState(null);

  const getAuthenticatedOptions = useCallback(
    (method = "GET", body = null) => {
      const headers = getActorHeaders(association);

      if (body !== null) {
        headers["Content-Type"] = "application/json";
      }

      return {
        method,
        credentials: "include",
        headers,
        ...(body !== null
          ? { body: JSON.stringify(body) }
          : {}),
      };
    },
    [
      association?.actor_type,
      association?.actor_id,
      association?.staff_id,
    ]
  );

  const collectionUrl = useMemo(() => {
    if (!business || !client) return null;
    return `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}`;
  }, [business, client]);

  const fetchSchedules = useCallback(async ({ quiet = false } = {}) => {
    if (!collectionUrl || !association) {
      setError("Workspace information is missing. Refresh the page and try again.");
      setLoading(false);
      setRefreshing(false);
      return;
    }
    if (quiet) setRefreshing(true);
    else setLoading(true);

    try {
      const response = await fetch(
        `${collectionUrl}/task-schedules?include_inactive=true`,
        getAuthenticatedOptions("GET")
      );
      const data = await readResponse(response, "Failed to fetch task schedules.");
      if (data.success !== true || !Array.isArray(data.schedules)) {
        throw new Error("The server returned an invalid schedule collection.");
      }
      setSchedules(data.schedules);
      setSelectedSchedule((current) => current
        ? data.schedules.find((item) => item.schedule_id === current.schedule_id) ?? null
        : null
      );
      setError(null);
    } catch (err) {
      console.error("Failed to fetch task schedules:", err);
      setError(err.message || "Unable to load task schedules.");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [collectionUrl, association, getAuthenticatedOptions]);

  const fetchReferenceData = useCallback(async () => {
    if (!collectionUrl || !association) return;
    const warnings = [];

    const fetchCollection = async (path, expectedKey, directArray = false) => {
      const response = await fetch(`${collectionUrl}/${path}`, getAuthenticatedOptions("GET"));
      const data = await readResponse(response, `Unable to load ${path}.`);
      const values = directArray ? data : data?.[expectedKey];
      if (!Array.isArray(values)) throw new Error(`Invalid ${path} response.`);
      return values;
    };

    const [departmentResult, roomResult, locationResult] = await Promise.allSettled([
      canViewDepartments ? fetchCollection("departments", "departments") : Promise.resolve([]),
      canViewRooms ? fetchCollection("rooms", null, true) : Promise.resolve([]),
      canViewLocations ? fetchCollection("locations", "locations") : Promise.resolve([]),
    ]);

    const resolveResult = (result, label) => {
      if (result.status === "fulfilled") return result.value;
      warnings.push(label);
      console.warn(`Unable to load ${label}:`, result.reason);
      return [];
    };

    setDepartments(resolveResult(departmentResult, "department options"));
    setRooms(resolveResult(roomResult, "room options"));
    setLocations(resolveResult(locationResult, "location options"));
    setDirectoryNotice(warnings.length ? `Some reference data could not be loaded (${warnings.join(", ")}). Existing schedules remain available, but corresponding target choices may be limited.` : null);
  }, [collectionUrl, association, getAuthenticatedOptions, canViewDepartments, canViewRooms, canViewLocations]);

  const refreshAll = async () => {
    await Promise.all([fetchSchedules({ quiet: true }), fetchReferenceData()]);
  };

  useEffect(() => {
    if (!canView) {
      setSchedules([]);
      setError(null);
      setLoading(false);
      setRefreshing(false);
      return;
    }
    fetchSchedules();
    fetchReferenceData();
  }, [canView, fetchSchedules, fetchReferenceData]);

  useEffect(() => {
    if (!selectedSchedule && !formMode && !lifecycleTarget) return;
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        if (lifecycleTarget && !updatingScheduleId) setLifecycleTarget(null);
        else if (formMode && !savingForm) {
          setFormMode(null);
          setEditingSchedule(null);
        } else if (selectedSchedule) setSelectedSchedule(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedSchedule, formMode, lifecycleTarget, updatingScheduleId, savingForm]);

  const departmentMap = useMemo(() => new Map(departments.map((item) => [item.department_id, item.name])), [departments]);
  const roomMap = useMemo(() => new Map(rooms.map((item) => [item.room_id, getRoomLabel(item)])), [rooms]);
  const locationMap = useMemo(() => new Map(locations.map((item) => [item.location_id, item.name])), [locations]);

  const targetLabelFor = useCallback((schedule) => {
    if (schedule.room_id) return roomMap.get(schedule.room_id) || `Room · ${String(schedule.room_id).slice(0, 8)}`;
    if (schedule.location_id) return locationMap.get(schedule.location_id) || `Location · ${String(schedule.location_id).slice(0, 8)}`;
    return "Department only";
  }, [roomMap, locationMap]);

  const statistics = useMemo(() => {
    const active = schedules.filter((item) => item.is_active).length;
    const withTarget = schedules.filter((item) => item.room_id || item.location_id).length;
    const upcoming = schedules.filter((item) => item.is_active && item.next_run_at).length;
    return {
      total: schedules.length,
      active,
      inactive: schedules.length - active,
      targeted: withTarget,
      upcoming,
    };
  }, [schedules]);

  const filteredSchedules = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return schedules
      .filter((schedule) => {
        const departmentName = departmentMap.get(schedule.department_id) || "";
        const targetLabel = targetLabelFor(schedule);
        const matchesSearch = !query || [
          schedule.name,
          schedule.description,
          departmentName,
          targetLabel,
          schedule.schedule_id,
        ].some((value) => String(value ?? "").toLowerCase().includes(query));
        const matchesStatus = statusFilter === "all" ||
          (statusFilter === "active" && schedule.is_active) ||
          (statusFilter === "inactive" && !schedule.is_active);
        const matchesFrequency = frequencyFilter === "all" || enumValue(schedule.frequency) === frequencyFilter;
        const matchesDepartment = departmentFilter === "all" || schedule.department_id === departmentFilter;
        return matchesSearch && matchesStatus && matchesFrequency && matchesDepartment;
      })
      .sort((a, b) => {
        if (!a.next_run_at && !b.next_run_at) return String(a.name).localeCompare(String(b.name));
        if (!a.next_run_at) return 1;
        if (!b.next_run_at) return -1;
        return new Date(a.next_run_at) - new Date(b.next_run_at);
      });
  }, [schedules, searchQuery, statusFilter, frequencyFilter, departmentFilter, departmentMap, targetLabelFor]);

  const hasFilters = searchQuery.trim() || statusFilter !== "all" || frequencyFilter !== "all" || departmentFilter !== "all";
  const clearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
    setFrequencyFilter("all");
    setDepartmentFilter("all");
  };

  const openCreateForm = () => {
    if (!canCreate || savingForm || updatingScheduleId) return;
    setEditingSchedule(null);
    setFormError(null);
    setNotice(null);
    setFormMode("create");
  };

  const openEditForm = (schedule) => {
    if (!(canUpdate || canReschedule) || savingForm || updatingScheduleId) return;
    setSelectedSchedule(null);
    setEditingSchedule(schedule);
    setFormError(null);
    setNotice(null);
    setFormMode("edit");
  };

  const closeForm = useCallback(() => {
    if (savingForm) return;
    setFormMode(null);
    setEditingSchedule(null);
    setFormError(null);
  }, [savingForm]);

  const saveSchedule = async (payload) => {
    if (!formMode || savingForm || !collectionUrl) return;
    const isEdit = formMode === "edit";
    if ((isEdit && !canUpdate && !canReschedule) || (!isEdit && !canCreate)) {
      setFormError("Your current workspace cannot perform this operation.");
      return;
    }
    const scheduleId = editingSchedule?.schedule_id;
    if (isEdit && !scheduleId) {
      setFormError("The schedule to update could not be identified.");
      return;
    }

    try {
      setSavingForm(true);
      setFormError(null);
      setNotice(null);
      const response = await fetch(
        isEdit ? `${collectionUrl}/task-schedules/${encodeURIComponent(scheduleId)}` : `${collectionUrl}/task-schedules`,
        getAuthenticatedOptions(isEdit ? "PATCH" : "POST", payload)
      );
      const data = await readResponse(response, isEdit ? "Unable to update the schedule." : "Unable to create the schedule.");
      if (data.success !== true || !data.schedule?.schedule_id) {
        throw new Error("The server returned an invalid schedule response.");
      }
      const saved = data.schedule;
      setSchedules((current) => isEdit
        ? current.map((item) => item.schedule_id === saved.schedule_id ? saved : item)
        : [saved, ...current.filter((item) => item.schedule_id !== saved.schedule_id)]
      );
      setSelectedSchedule(null);
      setFormMode(null);
      setEditingSchedule(null);
      setNotice({ type: "success", message: `${saved.name} was ${isEdit ? "updated" : "created"} successfully.` });
    } catch (err) {
      console.error(isEdit ? "Task schedule update failed:" : "Task schedule creation failed:", err);
      setFormError(err.message || (isEdit ? "Unable to update the schedule." : "Unable to create the schedule."));
    } finally {
      setSavingForm(false);
    }
  };

  const openLifecycleDialog = (schedule, action) => {
    if (savingForm || updatingScheduleId || !["activate", "deactivate"].includes(action)) return;
    if (action === "activate" ? !canActivate : !canDeactivate) return;
    if ((action === "activate" && schedule.is_active) || (action === "deactivate" && !schedule.is_active)) return;
    setNotice(null);
    setLifecycleError(null);
    setLifecycleTarget({ scheduleId: schedule.schedule_id, name: schedule.name, action });
  };

  const performLifecycleAction = async () => {
    if (!lifecycleTarget || updatingScheduleId || !collectionUrl) return;
    const { scheduleId, name, action } = lifecycleTarget;
    if (action === "activate" ? !canActivate : !canDeactivate) {
      setLifecycleError("Your current workspace cannot perform this operation.");
      return;
    }
    try {
      setUpdatingScheduleId(scheduleId);
      setLifecycleError(null);
      setNotice(null);
      const response = await fetch(
        `${collectionUrl}/task-schedules/${encodeURIComponent(scheduleId)}/${action}`,
        getAuthenticatedOptions("POST")
      );
      const data = await readResponse(response, `Unable to ${action} the schedule.`);
      const expectedActive = action === "activate";
      if (data.success !== true || data.schedule?.schedule_id !== scheduleId || data.schedule.is_active !== expectedActive) {
        throw new Error("The server returned an invalid schedule lifecycle response.");
      }
      setSchedules((current) => current.map((item) => item.schedule_id === scheduleId ? data.schedule : item));
      setSelectedSchedule((current) => current?.schedule_id === scheduleId ? data.schedule : current);
      setLifecycleTarget(null);
      setNotice({ type: "success", message: `${name} was ${action === "activate" ? "activated" : "deactivated"} successfully.` });
    } catch (err) {
      console.error(`Task schedule ${action} failed:`, err);
      setLifecycleError(err.message || `Unable to ${action} the schedule.`);
    } finally {
      setUpdatingScheduleId(null);
    }
  };

  if (!canView) {
    return (
      <div className="ts-page">
        <section className="ts-access-state" role="status">
          <div className="ts-empty-symbol">◷</div>
          <p className="ts-eyebrow">WORKSPACE ACCESS</p>
          <h2>Schedule access unavailable</h2>
          <p>Your current workspace does not have permission to view task schedules.</p>
        </section>
      </div>
    );
  }

  return (
    <div className="ts-page">
      <header className="ts-page-header">
        <div>
          <p className="ts-eyebrow">PROPERTY OPERATIONS</p>
          <h1>Task Schedules</h1>
          <p className="ts-page-description">Manage recurring operational work and keep every routine running on time.</p>
        </div>
        <div className="ts-header-actions">
          {canCreate && <button type="button" className="ts-primary-button" onClick={openCreateForm} disabled={savingForm || Boolean(updatingScheduleId)}><span aria-hidden="true">＋</span> Create schedule</button>}
          <button type="button" className="ts-refresh-button" onClick={refreshAll} disabled={loading || refreshing || savingForm || Boolean(updatingScheduleId)}><span className={refreshing ? "ts-spin" : ""}>↻</span>{refreshing ? "Refreshing…" : "Refresh"}</button>
        </div>
      </header>

      {error && <div className="ts-page-alert is-error" role="alert"><span>!</span><p>{error}</p><button type="button" onClick={() => fetchSchedules()}>Retry</button></div>}
      {notice && <div className={`ts-page-alert is-${notice.type}`} role="status"><span>{notice.type === "success" ? "✓" : "!"}</span><p>{notice.message}</p><button type="button" onClick={() => setNotice(null)} aria-label="Dismiss notification">×</button></div>}
      {directoryNotice && <div className="ts-page-alert is-info" role="status"><span>ⓘ</span><p>{directoryNotice}</p><button type="button" onClick={() => setDirectoryNotice(null)} aria-label="Dismiss notification">×</button></div>}

      <section className="ts-stats-grid" aria-label="Schedule statistics">
        <article className="ts-stat-card"><span className="ts-stat-icon is-violet">◷</span><div><strong>{statistics.total}</strong><span>Total schedules</span></div><small>Across this workspace</small></article>
        <article className="ts-stat-card"><span className="ts-stat-icon is-green">✓</span><div><strong>{statistics.active}</strong><span>Active schedules</span></div><small>Currently enabled</small></article>
        <article className="ts-stat-card"><span className="ts-stat-icon is-amber">Ⅱ</span><div><strong>{statistics.inactive}</strong><span>Inactive schedules</span></div><small>Temporarily paused</small></article>
        <article className="ts-stat-card"><span className="ts-stat-icon is-blue">⌖</span><div><strong>{statistics.targeted}</strong><span>Targeted routines</span></div><small>{statistics.upcoming} with a next run</small></article>
      </section>

      <section className="ts-toolbar">
        <div className="ts-search-wrap"><span aria-hidden="true">⌕</span><input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} placeholder="Search schedules, departments, targets…" aria-label="Search task schedules" /></div>
        <div className="ts-filter-group">
          <label><span>Status</span><select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}><option value="all">All statuses</option><option value="active">Active</option><option value="inactive">Inactive</option></select></label>
          <label><span>Frequency</span><select value={frequencyFilter} onChange={(event) => setFrequencyFilter(event.target.value)}><option value="all">All frequencies</option>{FREQUENCIES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}</select></label>
          <label><span>Department</span><select value={departmentFilter} onChange={(event) => setDepartmentFilter(event.target.value)}><option value="all">All departments</option>{departments.map((item) => <option key={item.department_id} value={item.department_id}>{item.name}</option>)}</select></label>
          {hasFilters && <button type="button" className="ts-clear-filters" onClick={clearFilters}>Clear filters</button>}
        </div>
      </section>

      <div className="ts-directory-heading">
        <div><p className="ts-eyebrow">SCHEDULE DIRECTORY</p><h2>Recurring routines</h2><p>{loading ? "Loading schedules…" : `${filteredSchedules.length} of ${schedules.length} schedules`}</p></div>
        <span className="ts-directory-note">Next run times are shown in each schedule's configured timezone.</span>
      </div>

      {loading && schedules.length === 0 && <section className="ts-schedule-grid" aria-label="Loading schedules">{Array.from({ length: 4 }).map((_, index) => <ScheduleSkeleton key={index} />)}</section>}

      {!loading && schedules.length === 0 && !error && (
        <section className="ts-empty-state"><div className="ts-empty-symbol">◷</div><p className="ts-eyebrow">GET STARTED</p><h3>No task schedules yet</h3><p>Create a recurring routine to automate repeatable operational work for your teams.</p>{canCreate && <button type="button" className="ts-primary-button" onClick={openCreateForm}>＋ Create first schedule</button>}</section>
      )}

      {!loading && schedules.length > 0 && filteredSchedules.length === 0 && (
        <section className="ts-empty-state is-compact"><div className="ts-empty-symbol">⌕</div><h3>No matching schedules</h3><p>Try changing your search or filters.</p><button type="button" className="ts-secondary-button" onClick={clearFilters}>Clear filters</button></section>
      )}

      {filteredSchedules.length > 0 && (
        <section className="ts-schedule-grid" aria-label="Task schedules">
          {filteredSchedules.map((schedule) => (
            <ScheduleCard
              key={schedule.schedule_id}
              schedule={schedule}
              departmentName={departmentMap.get(schedule.department_id)}
              targetLabel={targetLabelFor(schedule)}
              canEdit={canUpdate || canReschedule}
              canActivate={canActivate}
              canDeactivate={canDeactivate}
              busy={savingForm || updatingScheduleId === schedule.schedule_id || Boolean(updatingScheduleId)}
              onOpen={setSelectedSchedule}
              onEdit={openEditForm}
              onLifecycle={openLifecycleDialog}
            />
          ))}
        </section>
      )}

      <footer className="ts-page-footer"><span>Schedule configuration is managed by your active workspace.</span><span>{refreshing ? "Synchronizing…" : "Data synchronized on refresh"}</span></footer>

      {formMode && <ScheduleFormDrawer mode={formMode} schedule={editingSchedule} departments={departments} rooms={rooms} locations={locations} canUpdate={canUpdate} canReschedule={canReschedule} canViewRooms={canViewRooms} canViewLocations={canViewLocations} saving={savingForm} error={formError} onClose={closeForm} onSubmit={saveSchedule} onClearError={() => setFormError(null)} />}

      {selectedSchedule && <ScheduleDetailsDrawer schedule={selectedSchedule} departmentName={departmentMap.get(selectedSchedule.department_id)} targetLabel={targetLabelFor(selectedSchedule)} onClose={() => setSelectedSchedule(null)} onEdit={openEditForm} canEdit={canUpdate || canReschedule} />}

      {lifecycleTarget && <LifecycleDialog target={lifecycleTarget} saving={updatingScheduleId === lifecycleTarget.scheduleId} error={lifecycleError} onClose={() => { if (!updatingScheduleId) { setLifecycleTarget(null); setLifecycleError(null); } }} onConfirm={performLifecycleAction} />}
    </div>
  );
}
