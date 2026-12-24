import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./TaskScheduleOccurrencesPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

const OCCURRENCE_STATUSES = [
  { value: "pending", label: "Pending" },
  { value: "generated", label: "Generated" },
  { value: "failed", label: "Failed" },
  { value: "skipped", label: "Skipped" },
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

function formatDateTime(value, timezone) {
  if (!value) return "Not recorded";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";

  try {
    return new Intl.DateTimeFormat([], {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      timeZone: timezone || undefined,
      timeZoneName: timezone ? "short" : undefined,
    }).format(date);
  } catch {
    return date.toLocaleString([], {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }
}

function shortId(value) {
  if (!value) return "—";
  const text = String(value);
  return `${text.slice(0, 8)}…${text.slice(-4)}`;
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

function OccurrenceStatusBadge({ status }) {
  const value = String(enumValue(status) || "unknown").toLowerCase();
  return (
    <span className={`tso-status-badge tso-status-${value}`}>
      <span className="tso-status-dot" aria-hidden="true" />
      {humanize(value)}
    </span>
  );
}

function StatCard({ label, value, tone, note }) {
  return (
    <article className="tso-stat-card">
      <span className={`tso-stat-mark is-${tone}`} aria-hidden="true" />
      <div className="tso-stat-copy">
        <strong>{value}</strong>
        <span>{label}</span>
      </div>
      <small>{note}</small>
    </article>
  );
}

function OccurrenceSkeleton() {
  return (
    <div className="tso-skeleton-row" aria-hidden="true">
      <span />
      <div><span /><span /><span /></div>
      <span />
      <span />
    </div>
  );
}

function DetailField({ label, value, mono = false, full = false }) {
  return (
    <div className={`tso-detail-field${full ? " is-full" : ""}`}>
      <span>{label}</span>
      <strong className={mono ? "is-mono" : ""}>{value || "—"}</strong>
    </div>
  );
}

function OccurrenceDetailsDrawer({
  occurrence,
  scheduleName,
  timezone,
  loading,
  error,
  canRetry,
  retrying,
  onClose,
  onRetry,
}) {
  if (!occurrence) return null;
  const status = enumValue(occurrence.status);
  const retryAllowed = status === "failed" && canRetry;

  return (
    <div
      className="tso-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !retrying) onClose();
      }}
    >
      <aside className="tso-drawer" role="dialog" aria-modal="true" aria-labelledby="tso-drawer-title">
        <header className="tso-drawer-header">
          <div>
            <p className="tso-eyebrow">OCCURRENCE DETAILS</p>
            <h2 id="tso-drawer-title">Execution record</h2>
            <span className="tso-drawer-id">{shortId(occurrence.occurrence_id)}</span>
          </div>
          <button type="button" className="tso-icon-button" onClick={onClose} disabled={retrying} aria-label="Close details">×</button>
        </header>

        <div className="tso-drawer-body">
          {loading && <div className="tso-drawer-loading">Refreshing occurrence details…</div>}
          {error && <div className="tso-inline-alert is-error" role="alert">{error}</div>}

          <section className="tso-detail-summary">
            <div>
              <span className="tso-detail-label">Current status</span>
              <OccurrenceStatusBadge status={occurrence.status} />
            </div>
            <div>
              <span className="tso-detail-label">Scheduled for</span>
              <strong>{formatDateTime(occurrence.scheduled_for, timezone)}</strong>
            </div>
          </section>

          <section className="tso-detail-section">
            <h3>Schedule</h3>
            <div className="tso-detail-grid">
              <DetailField label="Schedule name" value={scheduleName || "Schedule unavailable"} />
              <DetailField label="Schedule ID" value={shortId(occurrence.schedule_id)} mono />
            </div>
          </section>

          <section className="tso-detail-section">
            <h3>Execution</h3>
            <div className="tso-detail-grid">
              <DetailField label="Attempt count" value={String(occurrence.attempt_count ?? 0)} />
              <DetailField label="Last attempt" value={formatDateTime(occurrence.last_attempt_at, timezone)} />
              <DetailField label="Generated at" value={formatDateTime(occurrence.generated_at, timezone)} />
              <DetailField label="Operational task ID" value={occurrence.task_id ? shortId(occurrence.task_id) : "No task generated"} mono />
              {status === "failed" && <DetailField label="Failure reason" value={occurrence.failure_reason || "No failure reason recorded"} full />}
              {status === "skipped" && <DetailField label="Skip reason" value={occurrence.skip_reason || "No skip reason recorded"} full />}
            </div>
          </section>

          <section className="tso-detail-section">
            <h3>Record history</h3>
            <div className="tso-detail-grid">
              <DetailField label="Created" value={formatDateTime(occurrence.created_at)} />
              <DetailField label="Last updated" value={formatDateTime(occurrence.updated_at)} />
            </div>
          </section>

          {retryAllowed && (
            <div className="tso-retry-explainer">
              <strong>Retry is available</strong>
              <p>This failed occurrence can be queued again. The attempt count changes when the scheduler actually processes it.</p>
              <button type="button" className="tso-primary-button" onClick={() => onRetry(occurrence)} disabled={retrying}>
                Retry occurrence
              </button>
            </div>
          )}

          {status === "failed" && !canRetry && (
            <div className="tso-permission-note">Your current workspace can inspect this failed occurrence but cannot retry it.</div>
          )}
        </div>
      </aside>
    </div>
  );
}

function RetryDialog({ occurrence, scheduleName, saving, error, onClose, onConfirm }) {
  if (!occurrence) return null;
  return (
    <div
      className="tso-confirm-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <section className="tso-confirm-dialog" role="alertdialog" aria-modal="true" aria-labelledby="tso-retry-title">
        <div className="tso-confirm-symbol" aria-hidden="true">↻</div>
        <p className="tso-eyebrow">OCCURRENCE RETRY</p>
        <h2 id="tso-retry-title">Retry this occurrence?</h2>
        <p>The failed occurrence will return to Pending. The scheduler will handle the next execution attempt.</p>
        <strong className="tso-confirm-target">{scheduleName || "Task schedule"}</strong>
        <span className="tso-confirm-subtarget">Scheduled for {formatDateTime(occurrence.scheduled_for)}</span>
        {error && <div className="tso-inline-alert is-error" role="alert">{error}</div>}
        <div className="tso-confirm-actions">
          <button type="button" className="tso-secondary-button" onClick={onClose} disabled={saving}>Cancel</button>
          <button type="button" className="tso-primary-button" onClick={onConfirm} disabled={saving}>{saving ? "Queueing retry…" : "Confirm retry"}</button>
        </div>
      </section>
    </div>
  );
}

export default function TaskScheduleOccurrencesPanel({ association, initialScheduleId = null }) {
  const business = association?.business_id;
  const client = association?.client_id;

  const canView = hasPermission(association, "task_schedule.view");
  const canRetry = hasPermission(association, "task_schedule_occurrence.retry");

  const [occurrences, setOccurrences] = useState([]);
  const [schedules, setSchedules] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [referenceNotice, setReferenceNotice] = useState(null);
  const [notice, setNotice] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [scheduleFilter, setScheduleFilter] = useState(initialScheduleId || "all");

  const [selectedOccurrence, setSelectedOccurrence] = useState(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [detailsError, setDetailsError] = useState(null);
  const [retryTarget, setRetryTarget] = useState(null);
  const [retryingId, setRetryingId] = useState(null);
  const [retryError, setRetryError] = useState(null);

  const getAuthenticatedOptions = useCallback(
    (method = "GET") => {
      return {
        method,
        credentials: "include",
        headers: getActorHeaders(association),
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

  const scheduleMap = useMemo(
    () => new Map(schedules.map((schedule) => [schedule.schedule_id, schedule])),
    [schedules]
  );

  const scheduleNameFor = useCallback((scheduleId) => {
    const schedule = scheduleMap.get(scheduleId);
    return schedule?.name || `Schedule · ${shortId(scheduleId)}`;
  }, [scheduleMap]);

  const timezoneFor = useCallback((scheduleId) => {
    return scheduleMap.get(scheduleId)?.timezone || undefined;
  }, [scheduleMap]);

  const fetchData = useCallback(async ({ quiet = false } = {}) => {
    if (!collectionUrl || !association) {
      setError("Workspace information is missing. Refresh the page and try again.");
      setLoading(false);
      setRefreshing(false);
      return;
    }

    if (quiet) setRefreshing(true);
    else setLoading(true);

    setError(null);
    setReferenceNotice(null);

    const fetchOccurrences = async () => {
      const response = await fetch(
        `${collectionUrl}/task-schedule-occurrences`,
        getAuthenticatedOptions("GET")
      );
      const data = await readResponse(response, "Failed to fetch schedule occurrences.");
      if (data.success !== true || !Array.isArray(data.occurrences)) {
        throw new Error("The server returned an invalid occurrence collection.");
      }
      return data.occurrences;
    };

    const fetchSchedules = async () => {
      const response = await fetch(
        `${collectionUrl}/task-schedules?include_inactive=true`,
        getAuthenticatedOptions("GET")
      );
      const data = await readResponse(response, "Failed to fetch task schedules.");
      if (data.success !== true || !Array.isArray(data.schedules)) {
        throw new Error("The server returned an invalid schedule collection.");
      }
      return data.schedules;
    };

    try {
      const [occurrenceResult, scheduleResult] = await Promise.allSettled([
        fetchOccurrences(),
        fetchSchedules(),
      ]);

      if (occurrenceResult.status === "rejected") {
        throw occurrenceResult.reason;
      }

      setOccurrences(occurrenceResult.value);
      if (scheduleResult.status === "fulfilled") {
        setSchedules(scheduleResult.value);
      } else {
        setSchedules([]);
        setReferenceNotice("Occurrences loaded, but schedule names could not be retrieved. Schedule IDs will be shown instead.");
        console.warn("Unable to load schedule names:", scheduleResult.reason);
      }

      setSelectedOccurrence((current) => current
        ? occurrenceResult.value.find((item) => item.occurrence_id === current.occurrence_id) ?? null
        : null
      );
    } catch (err) {
      console.error("Failed to fetch task schedule occurrences:", err);
      setError(err.message || "Unable to load task schedule occurrences.");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [collectionUrl, association, getAuthenticatedOptions]);

  useEffect(() => {
    if (!canView) {
      setOccurrences([]);
      setSchedules([]);
      setError(null);
      setLoading(false);
      setRefreshing(false);
      return;
    }
    fetchData();
  }, [canView, fetchData]);

  useEffect(() => {
    setScheduleFilter(initialScheduleId || "all");
  }, [initialScheduleId]);

  useEffect(() => {
    if (!selectedOccurrence && !retryTarget) return undefined;
    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        if (retryTarget && !retryingId) setRetryTarget(null);
        else if (selectedOccurrence && !retryingId) setSelectedOccurrence(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedOccurrence, retryTarget, retryingId]);

  const statistics = useMemo(() => ({
    total: occurrences.length,
    pending: occurrences.filter((item) => enumValue(item.status) === "pending").length,
    generated: occurrences.filter((item) => enumValue(item.status) === "generated").length,
    failed: occurrences.filter((item) => enumValue(item.status) === "failed").length,
    skipped: occurrences.filter((item) => enumValue(item.status) === "skipped").length,
  }), [occurrences]);

  const filteredOccurrences = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return occurrences
      .filter((occurrence) => {
        const matchesStatus = statusFilter === "all" || enumValue(occurrence.status) === statusFilter;
        const matchesSchedule = scheduleFilter === "all" || occurrence.schedule_id === scheduleFilter;
        const searchable = [
          occurrence.occurrence_id,
          occurrence.schedule_id,
          occurrence.task_id,
          scheduleNameFor(occurrence.schedule_id),
          occurrence.failure_reason,
          occurrence.skip_reason,
          occurrence.status,
        ];
        const matchesSearch = !query || searchable.some((value) => String(enumValue(value) ?? "").toLowerCase().includes(query));
        return matchesStatus && matchesSchedule && matchesSearch;
      })
      .sort((a, b) => new Date(b.scheduled_for).getTime() - new Date(a.scheduled_for).getTime());
  }, [occurrences, searchQuery, statusFilter, scheduleFilter, scheduleNameFor]);

  const hasFilters = Boolean(searchQuery.trim()) || statusFilter !== "all" || scheduleFilter !== "all";

  const clearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
    setScheduleFilter("all");
  };

  const openOccurrence = async (occurrence) => {
    if (!canView || !collectionUrl || detailsLoading) return;
    setSelectedOccurrence(occurrence);
    setDetailsError(null);
    setDetailsLoading(true);
    try {
      const response = await fetch(
        `${collectionUrl}/task-schedule-occurrences/${encodeURIComponent(occurrence.occurrence_id)}`,
        getAuthenticatedOptions("GET")
      );
      const data = await readResponse(response, "Unable to load occurrence details.");
      if (data.success !== true || data.occurrence?.occurrence_id !== occurrence.occurrence_id) {
        throw new Error("The server returned an invalid occurrence detail response.");
      }
      setSelectedOccurrence(data.occurrence);
      setOccurrences((current) => current.map((item) => item.occurrence_id === data.occurrence.occurrence_id ? data.occurrence : item));
    } catch (err) {
      console.error("Failed to fetch occurrence details:", err);
      setDetailsError(err.message || "Unable to load occurrence details.");
    } finally {
      setDetailsLoading(false);
    }
  };

  const openRetryDialog = (occurrence) => {
    if (!canRetry || enumValue(occurrence.status) !== "failed" || retryingId) return;
    setRetryError(null);
    setRetryTarget(occurrence);
  };

  const performRetry = async () => {
    if (!retryTarget || !canRetry || !collectionUrl || retryingId) return;
    if (enumValue(retryTarget.status) !== "failed") {
      setRetryError("Only failed occurrences can be retried.");
      return;
    }

    const occurrenceId = retryTarget.occurrence_id;
    try {
      setRetryingId(occurrenceId);
      setRetryError(null);
      setNotice(null);

      const response = await fetch(
        `${collectionUrl}/task-schedule-occurrences/${encodeURIComponent(occurrenceId)}/retry`,
        getAuthenticatedOptions("POST")
      );
      const data = await readResponse(response, "Unable to retry this occurrence.");
      if (
        data.success !== true ||
        data.occurrence?.occurrence_id !== occurrenceId ||
        enumValue(data.occurrence.status) !== "pending"
      ) {
        throw new Error("The server returned an invalid occurrence retry response.");
      }

      const updatedOccurrence = data.occurrence;
      setOccurrences((current) => current.map((item) => item.occurrence_id === occurrenceId ? updatedOccurrence : item));
      setSelectedOccurrence((current) => current?.occurrence_id === occurrenceId ? updatedOccurrence : current);
      setRetryTarget(null);
      setNotice({
        type: "success",
        message: `${scheduleNameFor(updatedOccurrence.schedule_id)} was queued for another execution attempt.`,
      });
    } catch (err) {
      console.error("Task schedule occurrence retry failed:", err);
      setRetryError(err.message || "Unable to retry this occurrence.");
    } finally {
      setRetryingId(null);
    }
  };

  if (!canView) {
    return (
      <div className="tso-page">
        <section className="tso-access-state" role="status">
          <div className="tso-empty-symbol" aria-hidden="true">◷</div>
          <p className="tso-eyebrow">WORKSPACE ACCESS</p>
          <h2>Occurrence access unavailable</h2>
          <p>Your current workspace does not have permission to view task schedule occurrences.</p>
        </section>
      </div>
    );
  }

  return (
    <div className="tso-page">
      <header className="tso-page-header">
        <div>
          <p className="tso-eyebrow">PROPERTY OPERATIONS</p>
          <h1>Task Schedule Occurrences</h1>
          <p className="tso-page-description">Inspect scheduled executions, understand failures and retry eligible occurrences.</p>
        </div>
        <div className="tso-header-actions">
          <button type="button" className="tso-refresh-button" onClick={() => fetchData({ quiet: true })} disabled={loading || refreshing || Boolean(retryingId)}>
            <span className={refreshing ? "tso-spin" : ""} aria-hidden="true">↻</span>
            {refreshing ? "Refreshing…" : "Refresh"}
          </button>
        </div>
      </header>

      {error && (
        <div className="tso-page-alert is-error" role="alert">
          <span aria-hidden="true">!</span><p>{error}</p>
          <button type="button" onClick={() => fetchData()}>Retry load</button>
        </div>
      )}
      {notice && (
        <div className={`tso-page-alert is-${notice.type}`} role="status">
          <span aria-hidden="true">✓</span><p>{notice.message}</p>
          <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss notification">×</button>
        </div>
      )}
      {referenceNotice && (
        <div className="tso-page-alert is-info" role="status">
          <span aria-hidden="true">ⓘ</span><p>{referenceNotice}</p>
          <button type="button" onClick={() => setReferenceNotice(null)} aria-label="Dismiss notification">×</button>
        </div>
      )}

      <section className="tso-stats-grid" aria-label="Occurrence statistics">
        <StatCard label="Total occurrences" value={statistics.total} tone="violet" note="Across this workspace" />
        <StatCard label="Pending" value={statistics.pending} tone="amber" note="Awaiting execution" />
        <StatCard label="Generated" value={statistics.generated} tone="green" note="Operational tasks created" />
        <StatCard label="Failed" value={statistics.failed} tone="red" note="Need attention" />
        <StatCard label="Skipped" value={statistics.skipped} tone="slate" note="Not executed" />
      </section>

      <section className="tso-toolbar" aria-label="Occurrence filters">
        <label className="tso-search-wrap">
          <span aria-hidden="true">⌕</span>
          <input
            type="search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Search schedule, occurrence, task or reason…"
            aria-label="Search occurrences"
          />
        </label>
        <div className="tso-filter-group">
          <label>
            <span>Status</span>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="all">All statuses</option>
              {OCCURRENCE_STATUSES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
            </select>
          </label>
          <label className="tso-schedule-filter">
            <span>Schedule</span>
            <select value={scheduleFilter} onChange={(event) => setScheduleFilter(event.target.value)}>
              <option value="all">All schedules</option>
              {schedules.map((schedule) => (
                <option key={schedule.schedule_id} value={schedule.schedule_id}>{schedule.name}</option>
              ))}
              {!schedules.length && scheduleFilter !== "all" && <option value={scheduleFilter}>{`Schedule · ${shortId(scheduleFilter)}`}</option>}
            </select>
          </label>
          {hasFilters && <button type="button" className="tso-clear-filters" onClick={clearFilters}>Clear filters</button>}
        </div>
      </section>

      <div className="tso-directory-heading">
        <div>
          <p className="tso-eyebrow">EXECUTION HISTORY</p>
          <h2>Occurrence records</h2>
          <p>{loading ? "Loading occurrences…" : `${filteredOccurrences.length} of ${occurrences.length} occurrences`}</p>
        </div>
        <span className="tso-directory-note">Scheduled times use the timezone configured on each parent schedule.</span>
      </div>

      {loading && occurrences.length === 0 && (
        <section className="tso-occurrence-list" aria-label="Loading occurrences">
          {Array.from({ length: 5 }).map((_, index) => <OccurrenceSkeleton key={index} />)}
        </section>
      )}

      {!loading && occurrences.length === 0 && !error && (
        <section className="tso-empty-state">
          <div className="tso-empty-symbol" aria-hidden="true">◷</div>
          <p className="tso-eyebrow">NO EXECUTION HISTORY</p>
          <h3>No occurrences have been created</h3>
          <p>Occurrences are created and processed by the internal task schedule runner when schedules become due.</p>
        </section>
      )}

      {!loading && occurrences.length > 0 && filteredOccurrences.length === 0 && (
        <section className="tso-empty-state is-compact">
          <div className="tso-empty-symbol" aria-hidden="true">⌕</div>
          <h3>No matching occurrences</h3>
          <p>Try changing your search or filters.</p>
          <button type="button" className="tso-secondary-button" onClick={clearFilters}>Clear filters</button>
        </section>
      )}

      {filteredOccurrences.length > 0 && (
        <section className="tso-occurrence-list" aria-label="Task schedule occurrences">
          {filteredOccurrences.map((occurrence) => {
            const status = enumValue(occurrence.status);
            const retryBusy = retryingId === occurrence.occurrence_id;
            return (
              <article className="tso-occurrence-card" key={occurrence.occurrence_id}>
                <div className={`tso-occurrence-rail is-${status}`} aria-hidden="true" />
                <div className="tso-occurrence-main">
                  <div className="tso-occurrence-topline">
                    <OccurrenceStatusBadge status={status} />
                    <span className="tso-occurrence-date">{formatDateTime(occurrence.scheduled_for, timezoneFor(occurrence.schedule_id))}</span>
                  </div>
                  <button type="button" className="tso-occurrence-title" onClick={() => openOccurrence(occurrence)} disabled={detailsLoading}>
                    <span>{scheduleNameFor(occurrence.schedule_id)}</span>
                    <span aria-hidden="true">↗</span>
                  </button>
                  <div className="tso-occurrence-meta">
                    <span>Occurrence <code>{shortId(occurrence.occurrence_id)}</code></span>
                    <span>Attempts <strong>{occurrence.attempt_count ?? 0}</strong></span>
                    {occurrence.task_id && <span>Task <code>{shortId(occurrence.task_id)}</code></span>}
                  </div>
                  {status === "failed" && occurrence.failure_reason && (
                    <p className="tso-occurrence-reason"><strong>Failure:</strong> {occurrence.failure_reason}</p>
                  )}
                  {status === "skipped" && occurrence.skip_reason && (
                    <p className="tso-occurrence-reason"><strong>Skipped:</strong> {occurrence.skip_reason}</p>
                  )}
                </div>
                <div className="tso-occurrence-actions">
                  <button type="button" className="tso-quiet-button" onClick={() => openOccurrence(occurrence)} disabled={detailsLoading}>View details</button>
                  {status === "failed" && canRetry && (
                    <button type="button" className="tso-retry-button" onClick={() => openRetryDialog(occurrence)} disabled={Boolean(retryingId) || retryBusy}>
                      {retryBusy ? "Queueing…" : "↻ Retry"}
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </section>
      )}

      <footer className="tso-page-footer">
        <span>Occurrence lifecycle is managed by the internal task schedule runner.</span>
        <span>{refreshing ? "Synchronizing…" : "Refresh to retrieve the latest execution state"}</span>
      </footer>

      <OccurrenceDetailsDrawer
        occurrence={selectedOccurrence}
        scheduleName={selectedOccurrence ? scheduleNameFor(selectedOccurrence.schedule_id) : null}
        timezone={selectedOccurrence ? timezoneFor(selectedOccurrence.schedule_id) : undefined}
        loading={detailsLoading}
        error={detailsError}
        canRetry={canRetry}
        retrying={Boolean(retryingId)}
        onClose={() => { if (!retryingId) { setSelectedOccurrence(null); setDetailsError(null); } }}
        onRetry={openRetryDialog}
      />

      <RetryDialog
        occurrence={retryTarget}
        scheduleName={retryTarget ? scheduleNameFor(retryTarget.schedule_id) : null}
        saving={Boolean(retryingId)}
        error={retryError}
        onClose={() => { if (!retryingId) { setRetryTarget(null); setRetryError(null); } }}
        onConfirm={performRetry}
      />
    </div>
  );
}
