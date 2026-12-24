import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./DepartmentsPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

function formatDate(value) {
  if (!value) return "Not recorded";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Not available";
  }

  return date.toLocaleString([], {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function DepartmentStatusBadge({ isActive }) {
  return (
    <span
      className={[
        "departments-status-badge",
        isActive
          ? "departments-status-badge--active"
          : "departments-status-badge--inactive",
      ].join(" ")}
    >
      <span className="departments-status-dot" />
      {isActive ? "Active" : "Inactive"}
    </span>
  );
}

function DepartmentCard({
  department,
  canEdit,
  canActivate,
  canDeactivate,
  onEdit,
  onLifecycleAction,
  busy,
  updating,
}) {
  const code = String(department.code || "--").toUpperCase();
  const canChangeLifecycle = department.is_active
    ? canDeactivate
    : canActivate;

  return (
    <article className="departments-card">
      <div className="departments-card-top">
        <div className="departments-card-code" aria-hidden="true">
          {code.slice(0, 3)}
        </div>
        <DepartmentStatusBadge isActive={department.is_active} />
      </div>

      <div className="departments-card-main">
        <p className="departments-card-eyebrow">DEPARTMENT</p>
        <h3>{department.name}</h3>
        <p className="departments-card-description">
          {department.description || "No description has been added yet."}
        </p>
      </div>

      <div className="departments-card-meta">
        <div>
          <span className="departments-meta-label">Department code</span>
          <strong>{code}</strong>
        </div>
        <div className="departments-card-updated">
          <span className="departments-meta-label">Last updated</span>
          <strong>{formatDate(department.updated_at)}</strong>
        </div>
      </div>

      {(canEdit || canChangeLifecycle) && (
        <div className="departments-card-actions departments-card-actions--lifecycle">
          <span>Department actions</span>
          <div className="departments-card-action-buttons">
            {canEdit && (
              <button
                type="button"
                className="departments-edit-button"
                onClick={() => onEdit(department)}
                disabled={busy}
                aria-label={`Edit ${department.name} department`}
              >
                <span aria-hidden="true">✎</span>
                Edit details
              </button>
            )}

            {canChangeLifecycle && (
              <button
                type="button"
                className={[
                  "departments-lifecycle-button",
                  department.is_active
                    ? "departments-lifecycle-button--deactivate"
                    : "departments-lifecycle-button--activate",
                ].join(" ")}
                onClick={() =>
                  onLifecycleAction(
                    department,
                    department.is_active ? "deactivate" : "activate"
                  )
                }
                disabled={busy}
                aria-label={`${department.is_active ? "Deactivate" : "Activate"} ${department.name} department`}
              >
                {updating ? (
                  <>
                    <span className="departments-inline-spinner" aria-hidden="true" />
                    Updating...
                  </>
                ) : department.is_active ? (
                  "Deactivate"
                ) : (
                  "Activate"
                )}
              </button>
            )}
          </div>
        </div>
      )}
    </article>
  );
}

function DepartmentFormDrawer({
  mode,
  department,
  onClose,
  onSubmit,
  saving,
  error,
  onClearError,
}) {
  const isEdit = mode === "edit";
  const [name, setName] = useState(department?.name ?? "");
  const [code, setCode] = useState(department?.code ?? "");
  const [description, setDescription] = useState(
    department?.description ?? ""
  );
  const [fieldErrors, setFieldErrors] = useState({});

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) {
        onClose();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  const normalizedName = name.trim();
  const normalizedCode = code.trim().toUpperCase();
  const normalizedDescription = description.trim() || null;

  const hasChanges = !isEdit || (
    normalizedName !== (department?.name ?? "") ||
    normalizedDescription !== (department?.description ?? null)
  );

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (saving) return;

    const nextErrors = {};

    if (!normalizedName) {
      nextErrors.name = "Department name cannot be empty.";
    }

    if (!isEdit) {
      if (!normalizedCode) {
        nextErrors.code = "Department code cannot be empty.";
      } else if (!/^[A-Z0-9_]+$/.test(normalizedCode)) {
        nextErrors.code =
          "Use uppercase letters, numbers, and underscores only.";
      }
    }

    setFieldErrors(nextErrors);

    if (Object.keys(nextErrors).length > 0) {
      return;
    }

    if (isEdit) {
      const payload = {};

      if (normalizedName !== (department?.name ?? "")) {
        payload.name = normalizedName;
      }

      if (normalizedDescription !== (department?.description ?? null)) {
        payload.description = normalizedDescription;
      }

      if (Object.keys(payload).length === 0) {
        return;
      }

      await onSubmit(payload);
      return;
    }

    await onSubmit({
      name: normalizedName,
      code: normalizedCode,
      description: normalizedDescription,
    });
  };

  return (
    <div
      className="departments-drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) {
          onClose();
        }
      }}
    >
      <aside
        className="departments-form-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="departments-form-title"
      >
        <header className="departments-drawer-header">
          <div>
            <p className="departments-eyebrow">
              {isEdit ? "DEPARTMENT SETTINGS" : "ORGANIZATION SETUP"}
            </p>
            <h2 id="departments-form-title">
              {isEdit ? "Edit department" : "Create department"}
            </h2>
            <p>
              {isEdit
                ? "Update the department name or its description."
                : "Add a department to organize your property operations."}
            </p>
          </div>
          <button
            type="button"
            className="departments-drawer-close"
            onClick={onClose}
            disabled={saving}
            aria-label="Close department form"
          >
            ×
          </button>
        </header>

        <form className="departments-form" onSubmit={handleSubmit} noValidate>
          {error && (
            <div className="departments-form-error" role="alert">
              <span aria-hidden="true">!</span>
              <p>{error}</p>
            </div>
          )}

          <div className="departments-form-section">
            <div className="departments-form-section-heading">
              <span className="departments-form-section-icon" aria-hidden="true">
                {isEdit ? "✎" : "+"}
              </span>
              <div>
                <h3>Department information</h3>
                <p>Enter the core details used across your workspace.</p>
              </div>
            </div>

            <label className="departments-field">
              <span>
                Department name <i aria-hidden="true">*</i>
              </span>
              <input
                type="text"
                value={name}
                onChange={(event) => {
                  setName(event.target.value);
                  setFieldErrors((current) => ({ ...current, name: "" }));
                  onClearError();
                }}
                placeholder="e.g. Housekeeping"
                autoComplete="off"
                autoFocus
                disabled={saving}
                aria-invalid={Boolean(fieldErrors.name)}
                aria-describedby={fieldErrors.name ? "department-name-error" : undefined}
              />
              {fieldErrors.name && (
                <small id="department-name-error" className="departments-field-error">
                  {fieldErrors.name}
                </small>
              )}
            </label>

            <label className="departments-field">
              <span>
                Department code <i aria-hidden="true">*</i>
              </span>
              <input
                type="text"
                value={code}
                onChange={(event) => {
                  setCode(event.target.value.toUpperCase());
                  setFieldErrors((current) => ({ ...current, code: "" }));
                  onClearError();
                }}
                placeholder="e.g. HK"
                autoComplete="off"
                disabled={isEdit || saving}
                readOnly={isEdit}
                aria-invalid={Boolean(fieldErrors.code)}
                aria-describedby="department-code-help"
              />
              <small id="department-code-help">
                {isEdit
                  ? "Department codes are permanent and cannot be changed."
                  : "Use uppercase letters, numbers, and underscores only."}
              </small>
              {fieldErrors.code && (
                <small className="departments-field-error">{fieldErrors.code}</small>
              )}
            </label>

            <label className="departments-field">
              <span>Description <em>Optional</em></span>
              <textarea
                value={description}
                onChange={(event) => {
                  setDescription(event.target.value);
                  onClearError();
                }}
                placeholder="Describe this department's responsibilities..."
                rows={5}
                disabled={saving}
              />
              <small>
                {isEdit
                  ? "Leave this empty to clear the existing description."
                  : "A short description helps identify the department's purpose."}
              </small>
            </label>
          </div>

          <div className="departments-form-footer">
            <button
              type="button"
              className="departments-form-cancel"
              onClick={onClose}
              disabled={saving}
            >
              Cancel
            </button>
            <button
              type="submit"
              className="departments-form-submit"
              disabled={saving || !hasChanges}
            >
              {saving ? (
                <>
                  <span className="departments-button-spinner" aria-hidden="true" />
                  Saving...
                </>
              ) : isEdit ? (
                "Save changes"
              ) : (
                "Create department"
              )}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
}

function DepartmentLifecycleDialog({
  target,
  onClose,
  onConfirm,
  saving,
  error,
}) {
  const isActivate = target.action === "activate";
  const actionLabel = isActivate ? "Activate" : "Deactivate";

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) {
        onClose();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  return (
    <div
      className="departments-confirm-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) {
          onClose();
        }
      }}
    >
      <section
        className="departments-confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="departments-confirm-title"
        aria-describedby="departments-confirm-description"
      >
        <div
          className={[
            "departments-confirm-icon",
            isActivate
              ? "departments-confirm-icon--activate"
              : "departments-confirm-icon--deactivate",
          ].join(" ")}
          aria-hidden="true"
        >
          {isActivate ? "↗" : "!"}
        </div>

        <p className="departments-eyebrow">DEPARTMENT LIFECYCLE</p>
        <h2 id="departments-confirm-title">
          {actionLabel} department?
        </h2>
        <p
          id="departments-confirm-description"
          className="departments-confirm-description"
        >
          Are you sure you want to {target.action} <strong>{target.name}</strong>?
          {isActivate
            ? " It will become active again and can receive new tasks."
            : " Inactive departments cannot receive new tasks."}
        </p>

        {error && (
          <div className="departments-confirm-error" role="alert">
            <span aria-hidden="true">!</span>
            {error}
          </div>
        )}

        <div className="departments-confirm-actions">
          <button
            type="button"
            className="departments-confirm-cancel"
            onClick={onClose}
            disabled={saving}
          >
            Cancel
          </button>
          <button
            type="button"
            className={[
              "departments-confirm-submit",
              isActivate
                ? "departments-confirm-submit--activate"
                : "departments-confirm-submit--deactivate",
            ].join(" ")}
            onClick={onConfirm}
            disabled={saving}
            autoFocus
          >
            {saving ? (
              <>
                <span className="departments-button-spinner" aria-hidden="true" />
                Updating...
              </>
            ) : (
              `${actionLabel} department`
            )}
          </button>
        </div>
      </section>
    </div>
  );
}

function DepartmentCardSkeleton() {
  return (
    <div className="departments-card departments-card-skeleton" aria-hidden="true">
      <div className="departments-skeleton-line departments-skeleton-code" />
      <div className="departments-skeleton-line departments-skeleton-status" />
      <div className="departments-skeleton-line departments-skeleton-heading" />
      <div className="departments-skeleton-line departments-skeleton-description" />
      <div className="departments-skeleton-line departments-skeleton-description departments-skeleton-description--short" />
      <div className="departments-skeleton-divider" />
      <div className="departments-skeleton-line departments-skeleton-meta" />
    </div>
  );
}

export default function DepartmentsPanel({ association }) {
  const business = association?.business_id;
  const client = association?.client_id;

  const [departments, setDepartments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");

  const [formMode, setFormMode] = useState(null);
  const [editingDepartment, setEditingDepartment] = useState(null);
  const [savingForm, setSavingForm] = useState(false);
  const [formError, setFormError] = useState(null);
  const [actionNotice, setActionNotice] = useState(null);

  const [lifecycleTarget, setLifecycleTarget] = useState(null);
  const [lifecycleError, setLifecycleError] = useState(null);
  const [updatingDepartmentId, setUpdatingDepartmentId] = useState(null);

  const canView = hasPermission(association, "department.view");
  const canCreate = hasPermission(association, "department.create");
  const canUpdate = hasPermission(association, "department.update");
  const canDeactivate = hasPermission(association, "department.deactivate");
  // Keep compatibility with the enum value previously shared ("department_activate").
  // Once the backend enum is normalized to "department.activate", this fallback can be removed.
  const canActivate =
    hasPermission(association, "department.activate") ||
    hasPermission(association, "department_activate");

  // -----------------------------------------
  // AUTHENTICATED REQUEST OPTIONS
  // -----------------------------------------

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
        ...(body !== null ? { body: JSON.stringify(body) } : {}),
      };
    },
    [
      association?.actor_type,
      association?.actor_id,
      association?.staff_id,
    ]
  );

  // -----------------------------------------
  // FETCH AUTHORIZED DEPARTMENT COLLECTION
  // -----------------------------------------

  const fetchDepartments = useCallback(
    async ({ quiet = false } = {}) => {
      if (!business || !client || !association) {
        setError("Workspace information is missing.");
        setLoading(false);
        setRefreshing(false);
        return;
      }

      if (!quiet) {
        setLoading(true);
      } else {
        setRefreshing(true);
      }

      try {
        const response = await fetch(
          `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/departments`,
          getAuthenticatedOptions("GET")
        );

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            data.detail || "Failed to fetch departments."
          );
        }

        if (
          data.success !== true ||
          !Array.isArray(data.departments)
        ) {
          throw new Error("Invalid department collection response.");
        }

        setDepartments(data.departments);
        setError(null);
      } catch (err) {
        console.error("Failed to fetch departments:", err);
        setError(
          err.message || "Unable to load department information."
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [business, client, association, getAuthenticatedOptions]
  );

  // -----------------------------------------
  // CREATE + EDIT DEPARTMENT
  // -----------------------------------------

  const openCreateForm = () => {
    if (!canCreate || savingForm || updatingDepartmentId) return;
    setEditingDepartment(null);
    setFormError(null);
    setActionNotice(null);
    setFormMode("create");
  };

  const openEditForm = (department) => {
    if (!canUpdate || savingForm || updatingDepartmentId) return;
    setEditingDepartment(department);
    setFormError(null);
    setActionNotice(null);
    setFormMode("edit");
  };

  const closeForm = useCallback(() => {
    if (savingForm) return;
    setFormMode(null);
    setEditingDepartment(null);
    setFormError(null);
  }, [savingForm]);

  const saveDepartment = async (payload) => {
    if (!formMode || savingForm) return;

    const isEdit = formMode === "edit";

    if ((isEdit && !canUpdate) || (!isEdit && !canCreate)) {
      setFormError("Your current workspace cannot perform this operation.");
      return;
    }

    if (!business || !client) {
      setFormError("Workspace information is missing. Refresh the page and try again.");
      return;
    }

    const departmentId = editingDepartment?.department_id;

    if (isEdit && !departmentId) {
      setFormError("The department to update could not be identified.");
      return;
    }

    const collectionUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/departments`;
    const requestUrl = isEdit
      ? `${collectionUrl}/${encodeURIComponent(departmentId)}`
      : collectionUrl;

    try {
      setSavingForm(true);
      setFormError(null);
      setActionNotice(null);

      const response = await fetch(
        requestUrl,
        getAuthenticatedOptions(isEdit ? "PATCH" : "POST", payload)
      );
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail
              .map((item) => item?.msg)
              .filter(Boolean)
              .join(" ")
          : data.detail;

        throw new Error(
          detail ||
          (isEdit
            ? "Unable to update the department."
            : "Unable to create the department.")
        );
      }

      if (
        data.success !== true ||
        !data.department ||
        !data.department.department_id
      ) {
        throw new Error("The server returned an invalid department response.");
      }

      const savedDepartment = data.department;

      if (isEdit) {
        setDepartments((current) =>
          current.map((item) =>
            item.department_id === savedDepartment.department_id
              ? savedDepartment
              : item
          )
        );
        setActionNotice({
          type: "success",
          message: `${savedDepartment.name} was updated successfully.`,
        });
      } else {
        setDepartments((current) => [
          savedDepartment,
          ...current.filter(
            (item) => item.department_id !== savedDepartment.department_id
          ),
        ]);
        setActionNotice({
          type: "success",
          message: `${savedDepartment.name} was created successfully.`,
        });
      }

      setFormMode(null);
      setEditingDepartment(null);
      setFormError(null);
    } catch (err) {
      console.error(
        isEdit ? "Department update failed:" : "Department creation failed:",
        err
      );
      setFormError(
        err.message ||
        (isEdit
          ? "Unable to update the department."
          : "Unable to create the department.")
      );
    } finally {
      setSavingForm(false);
    }
  };

  // -----------------------------------------
  // ACTIVATE + DEACTIVATE DEPARTMENT
  // -----------------------------------------

  const openLifecycleConfirmation = (department, action) => {
    if (
      savingForm ||
      updatingDepartmentId ||
      !["activate", "deactivate"].includes(action)
    ) {
      return;
    }

    const permitted = action === "activate" ? canActivate : canDeactivate;
    if (!permitted) return;

    if (
      (action === "activate" && department.is_active) ||
      (action === "deactivate" && !department.is_active)
    ) {
      return;
    }

    setActionNotice(null);
    setLifecycleError(null);
    setLifecycleTarget({
      departmentId: department.department_id,
      name: department.name,
      action,
    });
  };

  const closeLifecycleConfirmation = useCallback(() => {
    if (updatingDepartmentId) return;
    setLifecycleTarget(null);
    setLifecycleError(null);
  }, [updatingDepartmentId]);

  const performLifecycleAction = async () => {
    if (!lifecycleTarget || updatingDepartmentId) return;

    const { departmentId, name, action } = lifecycleTarget;
    const permitted = action === "activate" ? canActivate : canDeactivate;

    if (!permitted) {
      setLifecycleError("Your current workspace cannot perform this operation.");
      return;
    }

    if (!business || !client || !departmentId) {
      setLifecycleError("The department or workspace could not be identified.");
      return;
    }

    const expectedActiveState = action === "activate";
    const requestUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/departments/${encodeURIComponent(departmentId)}/${action}`;

    try {
      setUpdatingDepartmentId(departmentId);
      setLifecycleError(null);
      setActionNotice(null);

      const response = await fetch(
        requestUrl,
        getAuthenticatedOptions("POST")
      );
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail
              .map((item) => item?.msg)
              .filter(Boolean)
              .join(" ")
          : data.detail;
        throw new Error(
          detail || `Unable to ${action} the department.`
        );
      }

      if (
        data.success !== true ||
        !data.department ||
        data.department.department_id !== departmentId ||
        data.department.is_active !== expectedActiveState
      ) {
        throw new Error("The server returned an invalid department lifecycle response.");
      }

      const updatedDepartment = data.department;
      setDepartments((current) =>
        current.map((department) =>
          department.department_id === departmentId
            ? updatedDepartment
            : department
        )
      );

      setLifecycleTarget(null);
      setLifecycleError(null);
      setActionNotice({
        type: "success",
        message: `${name} was ${action === "activate" ? "activated" : "deactivated"} successfully.`,
      });
    } catch (err) {
      console.error(`Department ${action} failed:`, err);
      setLifecycleError(
        err.message || `Unable to ${action} the department.`
      );
    } finally {
      setUpdatingDepartmentId(null);
    }
  };

  // -----------------------------------------
  // INITIAL LOAD
  // -----------------------------------------

  useEffect(() => {
    if (!canView) {
      setDepartments([]);
      setError(null);
      setLoading(false);
      setRefreshing(false);
      return;
    }

    fetchDepartments();
  }, [canView, fetchDepartments]);

  // -----------------------------------------
  // DEPARTMENT STATISTICS
  // -----------------------------------------

  const statistics = useMemo(() => {
    const active = departments.filter(
      (department) => department.is_active
    ).length;

    return {
      total: departments.length,
      active,
      inactive: departments.length - active,
    };
  }, [departments]);

  // -----------------------------------------
  // SEARCH + STATUS FILTER
  // -----------------------------------------

  const filteredDepartments = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();

    return departments
      .filter((department) => {
        const matchesSearch =
          !query ||
          String(department.name ?? "").toLowerCase().includes(query) ||
          String(department.code ?? "").toLowerCase().includes(query) ||
          String(department.description ?? "").toLowerCase().includes(query);

        const matchesStatus =
          statusFilter === "all" ||
          (statusFilter === "active" && department.is_active) ||
          (statusFilter === "inactive" && !department.is_active);

        return matchesSearch && matchesStatus;
      })
      .sort((a, b) =>
        String(a.name ?? "").localeCompare(String(b.name ?? ""))
      );
  }, [departments, searchQuery, statusFilter]);

  const clearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
  };

  const hasActiveFilters =
    searchQuery.trim() !== "" || statusFilter !== "all";

  // -----------------------------------------
  // ACCESS GUARD
  // -----------------------------------------

  if (!canView) {
    return (
      <div className="departments-page">
        <section className="departments-access-state" role="status">
          <div className="departments-empty-icon" aria-hidden="true">
            <span>⌁</span>
          </div>
          <h2>Department access unavailable</h2>
          <p>
            Your current workspace does not have permission to view
            departments.
          </p>
        </section>
      </div>
    );
  }

  // -----------------------------------------
  // RENDER
  // -----------------------------------------

  return (
    <div className="departments-page">
      {/* PAGE HEADER */}
      <header className="departments-page-header">
        <div>
          <p className="departments-eyebrow">PROPERTY OPERATIONS</p>
          <h1>Departments</h1>
          <p className="departments-page-description">
            Organize your teams and manage the departments that keep your
            property running smoothly.
          </p>
        </div>

        <div className="departments-header-actions">
          {canCreate && (
            <button
              type="button"
              className="departments-create-button"
              onClick={openCreateForm}
              disabled={savingForm || Boolean(updatingDepartmentId)}
            >
              <span aria-hidden="true">＋</span>
              Create department
            </button>
          )}
          <button
            type="button"
            className="departments-refresh-button"
            onClick={() => fetchDepartments()}
            disabled={loading || refreshing || savingForm || Boolean(updatingDepartmentId)}
          >
            <span className={refreshing ? "departments-spin" : ""}>
              ↻
            </span>
            {refreshing ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </header>

      {/* ERROR BANNER */}
      {error && (
        <div className="departments-error-banner" role="alert">
          <span className="departments-error-icon">!</span>
          <div>
            <strong>Unable to load department information</strong>
            <p>{error}</p>
          </div>
          <button
            type="button"
            onClick={() => fetchDepartments()}
            disabled={loading || refreshing}
          >
            Try again
          </button>
        </div>
      )}

      {actionNotice && (
        <div className="departments-success-banner" role="status">
          <span aria-hidden="true">✓</span>
          <p>{actionNotice.message}</p>
          <button
            type="button"
            onClick={() => setActionNotice(null)}
            aria-label="Dismiss notification"
          >
            ×
          </button>
        </div>
      )}

      {/* SUMMARY CARDS */}
      <section className="departments-stats-grid" aria-label="Department summary">
        <article className="departments-stat-card departments-stat-card--total">
          <div className="departments-stat-topline">
            <span className="departments-stat-icon" aria-hidden="true">▦</span>
            <span className="departments-stat-kicker">OVERVIEW</span>
          </div>
          <p>Total departments</p>
          <strong>{loading ? "—" : statistics.total}</strong>
          <span>Departments visible to this workspace</span>
        </article>

        <article className="departments-stat-card departments-stat-card--active">
          <div className="departments-stat-topline">
            <span className="departments-stat-icon" aria-hidden="true">✓</span>
            <span className="departments-stat-kicker">AVAILABLE</span>
          </div>
          <p>Active departments</p>
          <strong>{loading ? "—" : statistics.active}</strong>
          <span>Available for operational use</span>
        </article>

        <article className="departments-stat-card departments-stat-card--inactive">
          <div className="departments-stat-topline">
            <span className="departments-stat-icon" aria-hidden="true">Ⅱ</span>
            <span className="departments-stat-kicker">ARCHIVED</span>
          </div>
          <p>Inactive departments</p>
          <strong>{loading ? "—" : statistics.inactive}</strong>
          <span>Not currently active</span>
        </article>
      </section>

      {/* FILTER TOOLBAR */}
      <section className="departments-toolbar" aria-label="Department filters">
        <label className="departments-search">
          <span aria-hidden="true">⌕</span>
          <input
            type="search"
            placeholder="Search by department name, code or description..."
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            aria-label="Search departments"
          />
          {searchQuery && (
            <button
              type="button"
              className="departments-search-clear"
              onClick={() => setSearchQuery("")}
              aria-label="Clear search"
            >
              ×
            </button>
          )}
        </label>

        <div className="departments-toolbar-actions">
          <label className="departments-filter-select">
            <span className="departments-filter-label">Status</span>
            <select
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
              aria-label="Filter departments by status"
            >
              <option value="all">All departments</option>
              <option value="active">Active</option>
              <option value="inactive">Inactive</option>
            </select>
          </label>

          {hasActiveFilters && (
            <button
              type="button"
              className="departments-clear-button"
              onClick={clearFilters}
            >
              Clear filters
            </button>
          )}
        </div>
      </section>

      {/* COLLECTION HEADING */}
      <div className="departments-grid-heading">
        <div>
          <p className="departments-eyebrow">YOUR ORGANIZATION</p>
          <h2>Department directory</h2>
          <p>
            {loading
              ? "Loading departments..."
              : `${filteredDepartments.length} of ${departments.length} departments`}
          </p>
        </div>
        <span className="departments-grid-hint">
          Department codes are permanent identifiers
        </span>
      </div>

      {/* LOADING STATE */}
      {loading && departments.length === 0 && (
        <section className="departments-card-grid" aria-label="Loading departments">
          {Array.from({ length: 6 }).map((_, index) => (
            <DepartmentCardSkeleton key={index} />
          ))}
        </section>
      )}

      {/* INITIAL EMPTY STATE */}
      {!loading && departments.length === 0 && !error && (
        <section className="departments-empty-state">
          <div className="departments-empty-icon" aria-hidden="true">▦</div>
          <p className="departments-eyebrow">GETTING STARTED</p>
          <h3>No departments yet</h3>
          <p>
            Departments created for this property will appear here. Once
            departments are configured, you can organize teams around them.
          </p>
        </section>
      )}

      {/* FILTERED EMPTY STATE */}
      {!loading && departments.length > 0 && filteredDepartments.length === 0 && (
        <section className="departments-empty-state departments-empty-state--compact">
          <div className="departments-empty-icon" aria-hidden="true">⌕</div>
          <h3>No matching departments</h3>
          <p>Try another search term or change the status filter.</p>
          <button type="button" onClick={clearFilters}>
            Clear filters
          </button>
        </section>
      )}

      {/* DEPARTMENT CARDS */}
      {filteredDepartments.length > 0 && (
        <section className="departments-card-grid" aria-label="Departments">
          {filteredDepartments.map((department) => (
            <DepartmentCard
              key={department.department_id}
              department={department}
              canEdit={canUpdate}
              canActivate={canActivate}
              canDeactivate={canDeactivate}
              onEdit={openEditForm}
              onLifecycleAction={openLifecycleConfirmation}
              busy={savingForm || Boolean(updatingDepartmentId)}
              updating={updatingDepartmentId === department.department_id}
            />
          ))}
        </section>
      )}

      <footer className="departments-page-footer">
        <span>Department information is provided by your active workspace.</span>
        <span>{refreshing ? "Synchronizing..." : "Data synchronized on refresh"}</span>
      </footer>

      {formMode && (
        <DepartmentFormDrawer
          mode={formMode}
          department={editingDepartment}
          onClose={closeForm}
          onSubmit={saveDepartment}
          saving={savingForm}
          error={formError}
          onClearError={() => setFormError(null)}
        />
      )}

      {lifecycleTarget && (
        <DepartmentLifecycleDialog
          target={lifecycleTarget}
          onClose={closeLifecycleConfirmation}
          onConfirm={performLifecycleAction}
          saving={updatingDepartmentId === lifecycleTarget.departmentId}
          error={lifecycleError}
        />
      )}
    </div>
  );
}
