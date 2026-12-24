import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./StaffsPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

const STAFF_ROLES = [
  { value: "front_office_manager", label: "Front Office Manager" },
  { value: "receptionist", label: "Receptionist" },
  { value: "housekeeping_supervisor", label: "Housekeeping Supervisor" },
  { value: "housekeeping_attendant", label: "Housekeeping Attendant" },
  { value: "department_staff", label: "Department Staff" },
];

function formatRole(value) {
  return (
    STAFF_ROLES.find((role) => role.value === value)?.label ||
    String(value || "Unknown role")
      .replace(/_/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase())
  );
}

function formatDate(value) {
  if (!value) return "Not recorded";

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";

  return date.toLocaleString([], {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function getInitials(name) {
  const parts = String(name || "Staff")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  return parts
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
}

function getApiError(data, fallback) {
  if (Array.isArray(data?.detail)) {
    const messages = data.detail
      .map((item) => item?.msg)
      .filter(Boolean);
    return messages.join(" ") || fallback;
  }

  return data?.detail || fallback;
}

function StaffStatusBadge({ isActive }) {
  return (
    <span
      className={[
        "staffs-status-badge",
        isActive
          ? "staffs-status-badge--active"
          : "staffs-status-badge--inactive",
      ].join(" ")}
    >
      <span className="staffs-status-dot" />
      {isActive ? "Active" : "Inactive"}
    </span>
  );
}

function StaffCard({
  staff,
  departmentName,
  canEdit,
  canActivate,
  canDeactivate,
  onEdit,
  onLifecycleAction,
  busy,
  updating,
}) {
  const canChangeLifecycle = staff.is_active ? canDeactivate : canActivate;

  return (
    <article className="staffs-card">
      <div className="staffs-card-top">
        <div className="staffs-identity">
          <div className="staffs-avatar" aria-hidden="true">
            {getInitials(staff.full_name)}
          </div>
          <div className="staffs-card-heading">
            <p className="staffs-card-eyebrow">TEAM MEMBER</p>
            <h3>{staff.full_name}</h3>
            <span className="staffs-role-label">{formatRole(staff.role)}</span>
          </div>
        </div>
        <StaffStatusBadge isActive={staff.is_active} />
      </div>

      <div className="staffs-card-details">
        <div className="staffs-detail-row">
          <span className="staffs-detail-icon" aria-hidden="true">▦</span>
          <div>
            <span className="staffs-meta-label">Department</span>
            <strong>{departmentName || "Department not available"}</strong>
          </div>
        </div>

        <div className="staffs-detail-row">
          <span className="staffs-detail-icon" aria-hidden="true">✉</span>
          <div>
            <span className="staffs-meta-label">Email</span>
            <strong>{staff.email || "Not provided"}</strong>
          </div>
        </div>

        <div className="staffs-detail-row">
          <span className="staffs-detail-icon" aria-hidden="true">⌕</span>
          <div>
            <span className="staffs-meta-label">Phone</span>
            <strong>{staff.phone || "Not provided"}</strong>
          </div>
        </div>
      </div>

      <div className="staffs-card-footer">
        <div className="staffs-account-status">
          <span className={staff.user_id ? "staffs-account-dot staffs-account-dot--linked" : "staffs-account-dot"} />
          {staff.user_id ? "Login linked" : "No login linked"}
        </div>
        <span className="staffs-updated-date">Updated {formatDate(staff.updated_at)}</span>
      </div>

      {(canEdit || canChangeLifecycle) && (
        <div className="staffs-card-actions">
          <span>Staff actions</span>
          <div className="staffs-card-action-buttons">
            {canEdit && (
              <button
                type="button"
                className="staffs-edit-button"
                onClick={() => onEdit(staff)}
                disabled={busy}
                aria-label={`Edit ${staff.full_name}`}
              >
                <span aria-hidden="true">✎</span>
                Edit details
              </button>
            )}

            {canChangeLifecycle && (
              <button
                type="button"
                className={[
                  "staffs-lifecycle-button",
                  staff.is_active
                    ? "staffs-lifecycle-button--deactivate"
                    : "staffs-lifecycle-button--activate",
                ].join(" ")}
                onClick={() =>
                  onLifecycleAction(
                    staff,
                    staff.is_active ? "deactivate" : "activate"
                  )
                }
                disabled={busy}
                aria-label={`${staff.is_active ? "Deactivate" : "Activate"} ${staff.full_name}`}
              >
                {updating ? (
                  <>
                    <span className="staffs-inline-spinner" aria-hidden="true" />
                    Updating...
                  </>
                ) : staff.is_active ? (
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

function StaffFormDrawer({
  mode,
  staff,
  departments,
  canUpdate,
  canChangeRole,
  canAssignDepartment,
  onClose,
  onSubmit,
  saving,
  error,
}) {
  const isEdit = mode === "edit";
  const [fullName, setFullName] = useState(staff?.full_name ?? "");
  const [departmentId, setDepartmentId] = useState(
    staff?.department_id ? String(staff.department_id) : ""
  );
  const [role, setRole] = useState(staff?.role ?? "receptionist");
  const [email, setEmail] = useState(staff?.email ?? "");
  const [phone, setPhone] = useState(staff?.phone ?? "");
  const [fieldErrors, setFieldErrors] = useState({});

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) onClose();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  const canEditNameAndContact = !isEdit || canUpdate;
  const canEditRole = !isEdit || canChangeRole;
  const canEditDepartment = !isEdit || canAssignDepartment;

  const availableDepartments = departments.filter(
    (department) =>
      department.is_active ||
      (isEdit && String(department.department_id) === String(staff?.department_id))
  );

  const normalizedName = fullName.trim();
  const normalizedEmail = email.trim().toLowerCase() || null;
  const normalizedPhone = phone.trim() || null;

  const hasChanges = !isEdit || (
    (canEditNameAndContact && normalizedName !== (staff?.full_name ?? "")) ||
    (canEditNameAndContact && normalizedEmail !== (staff?.email ?? null)) ||
    (canEditNameAndContact && normalizedPhone !== (staff?.phone ?? null)) ||
    (canEditRole && role !== staff?.role) ||
    (canEditDepartment && departmentId !== String(staff?.department_id ?? ""))
  );

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (saving) return;

    const nextErrors = {};

    if (!normalizedName) {
      nextErrors.fullName = "Staff name cannot be empty.";
    }

    if (!departmentId) {
      nextErrors.departmentId = "Select a department.";
    }

    if (!role) {
      nextErrors.role = "Select a staff role.";
    }

    setFieldErrors(nextErrors);
    if (Object.keys(nextErrors).length > 0) return;

    if (!isEdit) {
      await onSubmit({
        full_name: normalizedName,
        department_id: departmentId,
        role,
        email: normalizedEmail,
        phone: normalizedPhone,
      });
      return;
    }

    const payload = {};

    if (canEditNameAndContact) {
      if (normalizedName !== (staff?.full_name ?? "")) {
        payload.full_name = normalizedName;
      }
      if (normalizedEmail !== (staff?.email ?? null)) {
        payload.email = normalizedEmail;
      }
      if (normalizedPhone !== (staff?.phone ?? null)) {
        payload.phone = normalizedPhone;
      }
    }

    if (canEditRole && role !== staff?.role) payload.role = role;

    if (
      canEditDepartment &&
      departmentId !== String(staff?.department_id ?? "")
    ) {
      payload.department_id = departmentId;
    }

    if (Object.keys(payload).length === 0) return;
    await onSubmit(payload);
  };

  return (
    <div
      className="staffs-drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <aside
        className="staffs-form-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="staffs-form-title"
      >
        <header className="staffs-drawer-header">
          <div>
            <p className="staffs-eyebrow">
              {isEdit ? "STAFF PROFILE" : "TEAM MANAGEMENT"}
            </p>
            <h2 id="staffs-form-title">
              {isEdit ? "Edit staff member" : "Add staff member"}
            </h2>
            <p>
              {isEdit
                ? "Update the staff details and operational assignment."
                : "Add a team member and assign them to a department and role."}
            </p>
          </div>
          <button
            type="button"
            className="staffs-drawer-close"
            onClick={onClose}
            disabled={saving}
            aria-label="Close staff form"
          >
            ×
          </button>
        </header>

        <form className="staffs-form" onSubmit={handleSubmit} noValidate>
          {error && (
            <div className="staffs-form-error" role="alert">
              <span aria-hidden="true">!</span>
              <p>{error}</p>
            </div>
          )}

          <section className="staffs-form-section">
            <div className="staffs-form-section-heading">
              <span className="staffs-form-section-icon" aria-hidden="true">
                {isEdit ? "✎" : "+"}
              </span>
              <div>
                <h3>Personal information</h3>
                <p>Contact details used by your property team.</p>
              </div>
            </div>

            <label className="staffs-field">
              <span>Full name <i aria-hidden="true">*</i></span>
              <input
                type="text"
                value={fullName}
                onChange={(event) => {
                  setFullName(event.target.value);
                  setFieldErrors((current) => ({ ...current, fullName: "" }));
                }}
                placeholder="e.g. Aarav Sharma"
                autoComplete="name"
                autoFocus
                disabled={saving || !canEditNameAndContact}
                aria-invalid={Boolean(fieldErrors.fullName)}
              />
              {fieldErrors.fullName && (
                <small className="staffs-field-error">{fieldErrors.fullName}</small>
              )}
            </label>

            <div className="staffs-form-two-column">
              <label className="staffs-field">
                <span>Email <em>Optional</em></span>
                <input
                  type="email"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="name@example.com"
                  autoComplete="email"
                  disabled={saving || !canEditNameAndContact}
                />
              </label>

              <label className="staffs-field">
                <span>Phone <em>Optional</em></span>
                <input
                  type="tel"
                  value={phone}
                  onChange={(event) => setPhone(event.target.value)}
                  placeholder="Contact number"
                  autoComplete="tel"
                  disabled={saving || !canEditNameAndContact}
                />
              </label>
            </div>
          </section>

          <section className="staffs-form-section">
            <div className="staffs-form-section-heading">
              <span className="staffs-form-section-icon" aria-hidden="true">▦</span>
              <div>
                <h3>Operational assignment</h3>
                <p>Define the department and role for this staff member.</p>
              </div>
            </div>

            <label className="staffs-field">
              <span>Department <i aria-hidden="true">*</i></span>
              {canEditDepartment ? (
                <>
                  <select
                    value={departmentId}
                    onChange={(event) => {
                      setDepartmentId(event.target.value);
                      setFieldErrors((current) => ({ ...current, departmentId: "" }));
                    }}
                    disabled={saving || availableDepartments.length === 0}
                    aria-invalid={Boolean(fieldErrors.departmentId)}
                  >
                    <option value="">Select a department</option>
                    {availableDepartments.map((department) => (
                      <option
                        key={department.department_id}
                        value={String(department.department_id)}
                      >
                        {department.name}
                        {!department.is_active ? " (Inactive — current assignment)" : ""}
                      </option>
                    ))}
                  </select>
                  {availableDepartments.length === 0 && (
                    <small className="staffs-field-error">
                      No departments are available. Check department access and try again.
                    </small>
                  )}
                </>
              ) : (
                <div className="staffs-readonly-field">
                  {departments.find(
                    (item) => String(item.department_id) === String(staff?.department_id)
                  )?.name || "Current department"}
                </div>
              )}
              {fieldErrors.departmentId && (
                <small className="staffs-field-error">{fieldErrors.departmentId}</small>
              )}
            </label>

            <label className="staffs-field">
              <span>Staff role <i aria-hidden="true">*</i></span>
              {canEditRole ? (
                <select
                  value={role}
                  onChange={(event) => {
                    setRole(event.target.value);
                    setFieldErrors((current) => ({ ...current, role: "" }));
                  }}
                  disabled={saving}
                  aria-invalid={Boolean(fieldErrors.role)}
                >
                  {STAFF_ROLES.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              ) : (
                <div className="staffs-readonly-field">{formatRole(staff?.role)}</div>
              )}
              {fieldErrors.role && (
                <small className="staffs-field-error">{fieldErrors.role}</small>
              )}
            </label>

            <p className="staffs-form-note">
              Login-account linking is not changed from this form. Staff records can be created without a linked user account.
            </p>
          </section>

          <div className="staffs-form-footer">
            <button
              type="button"
              className="staffs-form-cancel"
              onClick={onClose}
              disabled={saving}
            >
              Cancel
            </button>
            <button
              type="submit"
              className="staffs-form-submit"
              disabled={saving || !hasChanges || (!isEdit && availableDepartments.length === 0)}
            >
              {saving ? (
                <>
                  <span className="staffs-button-spinner" aria-hidden="true" />
                  Saving...
                </>
              ) : isEdit ? (
                "Save changes"
              ) : (
                "Add staff member"
              )}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
}

function StaffLifecycleDialog({ target, onClose, onConfirm, saving, error }) {
  const isActivate = target.action === "activate";
  const actionLabel = isActivate ? "Activate" : "Deactivate";

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) onClose();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  return (
    <div
      className="staffs-confirm-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <section
        className="staffs-confirm-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="staffs-confirm-title"
        aria-describedby="staffs-confirm-description"
      >
        <div
          className={[
            "staffs-confirm-icon",
            isActivate
              ? "staffs-confirm-icon--activate"
              : "staffs-confirm-icon--deactivate",
          ].join(" ")}
          aria-hidden="true"
        >
          {isActivate ? "↗" : "!"}
        </div>

        <p className="staffs-eyebrow">STAFF LIFECYCLE</p>
        <h2 id="staffs-confirm-title">{actionLabel} staff member?</h2>
        <p id="staffs-confirm-description" className="staffs-confirm-description">
          Are you sure you want to {target.action} <strong>{target.name}</strong>?
          {isActivate
            ? " This staff record will become active again."
            : " This staff record will become inactive. The associated user account will not be changed."}
        </p>

        {error && (
          <div className="staffs-confirm-error" role="alert">
            <span aria-hidden="true">!</span>
            {error}
          </div>
        )}

        <div className="staffs-confirm-actions">
          <button
            type="button"
            className="staffs-confirm-cancel"
            onClick={onClose}
            disabled={saving}
          >
            Cancel
          </button>
          <button
            type="button"
            className={[
              "staffs-confirm-submit",
              isActivate
                ? "staffs-confirm-submit--activate"
                : "staffs-confirm-submit--deactivate",
            ].join(" ")}
            onClick={onConfirm}
            disabled={saving}
            autoFocus
          >
            {saving ? (
              <>
                <span className="staffs-button-spinner" aria-hidden="true" />
                Updating...
              </>
            ) : (
              `${actionLabel} staff member`
            )}
          </button>
        </div>
      </section>
    </div>
  );
}

function StaffCardSkeleton() {
  return (
    <div className="staffs-card staffs-card-skeleton" aria-hidden="true">
      <div className="staffs-skeleton-top">
        <div className="staffs-skeleton-avatar" />
        <div className="staffs-skeleton-title" />
      </div>
      <div className="staffs-skeleton-line" />
      <div className="staffs-skeleton-line staffs-skeleton-line--short" />
      <div className="staffs-skeleton-divider" />
      <div className="staffs-skeleton-line staffs-skeleton-line--meta" />
    </div>
  );
}

export default function StaffsPanel({ association }) {
  const business = association?.business_id;
  const client = association?.client_id;
  const actorType = association?.actor_type;
  const role = association?.role;

  const isHousekeepingSupervisor =
    actorType === "staff" && role === "housekeeping_supervisor";
  const isTenantWideViewer =
    (actorType === "staff" && role === "front_office_manager") ||
    (actorType === "tenant_member" && ["tenant_admin", "manager"].includes(role));

  const canView =
    hasPermission(association, "staff.view") &&
    (isHousekeepingSupervisor || isTenantWideViewer);
  const canCreate = hasPermission(association, "staff.create");
  const canUpdate = hasPermission(association, "staff.update");
  const canActivate = hasPermission(association, "staff.activate");
  const canDeactivate = hasPermission(association, "staff.deactivate");
  const canChangeRole = hasPermission(association, "staff.change_role");
  const canAssignDepartment = hasPermission(association, "staff.assign_department");
  const canEdit = canUpdate || canChangeRole || canAssignDepartment;
  const canViewDepartments = hasPermission(association, "department.view");

  const [staffMembers, setStaffMembers] = useState([]);
  const [departments, setDepartments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [departmentError, setDepartmentError] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [roleFilter, setRoleFilter] = useState("all");
  const [departmentFilter, setDepartmentFilter] = useState("all");

  const [formMode, setFormMode] = useState(null);
  const [editingStaff, setEditingStaff] = useState(null);
  const [savingForm, setSavingForm] = useState(false);
  const [formError, setFormError] = useState(null);
  const [actionNotice, setActionNotice] = useState(null);

  const [lifecycleTarget, setLifecycleTarget] = useState(null);
  const [lifecycleError, setLifecycleError] = useState(null);
  const [updatingStaffId, setUpdatingStaffId] = useState(null);

  const getAuthenticatedOptions = useCallback(
    (method = "GET", body = null) => {
      

      const headers = getActorHeaders(association);
      if (body !== null) headers["Content-Type"] = "application/json";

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

  const staffCollectionUrl = useMemo(() => {
    if (!business || !client) return null;

    const base = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/staff`;
    const path = isHousekeepingSupervisor ? "/my-department" : "";
    return `${base}${path}`;
  }, [business, client, isHousekeepingSupervisor]);

  const departmentsUrl = useMemo(() => {
    if (!business || !client) return null;
    return `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/departments`;
  }, [business, client]);

  const fetchDirectory = useCallback(
    async ({ quiet = false } = {}) => {
      if (!business || !client || !association || !staffCollectionUrl) {
        setError("Workspace information is missing.");
        setLoading(false);
        setRefreshing(false);
        return;
      }

      if (quiet) setRefreshing(true);
      else setLoading(true);

      setError(null);

      try {
        const staffRequest = fetch(
          `${staffCollectionUrl}?include_inactive=true`,
          getAuthenticatedOptions("GET")
        );

        const departmentRequest = canViewDepartments && departmentsUrl
          ? fetch(departmentsUrl, getAuthenticatedOptions("GET"))
          : Promise.resolve(null);

        const [staffResponse, departmentResponse] = await Promise.all([
          staffRequest,
          departmentRequest,
        ]);

        const staffData = await staffResponse.json().catch(() => ({}));
        if (!staffResponse.ok) {
          throw new Error(getApiError(staffData, "Failed to fetch staff records."));
        }
        if (staffData.success !== true || !Array.isArray(staffData.staff)) {
          throw new Error("Invalid staff collection response.");
        }

        setStaffMembers(staffData.staff);

        if (departmentResponse) {
          const departmentData = await departmentResponse.json().catch(() => ({}));
          if (!departmentResponse.ok) {
            setDepartments([]);
            setDepartmentError(
              getApiError(departmentData, "Unable to load department information.")
            );
          } else if (
            departmentData.success === true &&
            Array.isArray(departmentData.departments)
          ) {
            setDepartments(departmentData.departments);
            setDepartmentError(null);
          } else {
            setDepartments([]);
            setDepartmentError("Invalid department collection response.");
          }
        } else {
          setDepartments([]);
          setDepartmentError(null);
        }

        setActionNotice(null);
      } catch (err) {
        console.error("Failed to fetch staff directory:", err);
        setError(err.message || "Unable to load staff information.");
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [
      business,
      client,
      association,
      staffCollectionUrl,
      departmentsUrl,
      canViewDepartments,
      getAuthenticatedOptions,
    ]
  );

  const closeForm = useCallback(() => {
    if (savingForm) return;
    setFormMode(null);
    setEditingStaff(null);
    setFormError(null);
  }, [savingForm]);

  const openCreateForm = () => {
    if (!canCreate || savingForm || updatingStaffId) return;
    setEditingStaff(null);
    setFormError(null);
    setActionNotice(null);
    setFormMode("create");
  };

  const openEditForm = (staff) => {
    if (!canEdit || savingForm || updatingStaffId) return;
    setEditingStaff(staff);
    setFormError(null);
    setActionNotice(null);
    setFormMode("edit");
  };

  const saveStaff = async (payload) => {
    if (!formMode || savingForm) return false;

    const isEdit = formMode === "edit";
    if ((isEdit && !canEdit) || (!isEdit && !canCreate)) {
      setFormError("Your current workspace cannot perform this operation.");
      return false;
    }

    if (!business || !client) {
      setFormError("Workspace information is missing. Refresh the page and try again.");
      return false;
    }

    const staffId = editingStaff?.staff_id;
    if (isEdit && !staffId) {
      setFormError("The staff member to update could not be identified.");
      return false;
    }

    const collectionUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/staff`;
    const requestUrl = isEdit
      ? `${collectionUrl}/${encodeURIComponent(staffId)}`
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
        throw new Error(
          getApiError(
            data,
            isEdit ? "Unable to update the staff member." : "Unable to create the staff member."
          )
        );
      }

      if (
        data.success !== true ||
        !data.staff ||
        !data.staff.staff_id
      ) {
        throw new Error("The server returned an invalid staff response.");
      }

      const savedStaff = data.staff;

      setStaffMembers((current) =>
        isEdit
          ? current.map((item) =>
              item.staff_id === savedStaff.staff_id ? savedStaff : item
            )
          : [savedStaff, ...current.filter((item) => item.staff_id !== savedStaff.staff_id)]
      );

      setFormMode(null);
      setEditingStaff(null);
      setFormError(null);
      setActionNotice({
        type: "success",
        message: `${savedStaff.full_name} was ${isEdit ? "updated" : "added"} successfully.`,
      });
      return true;
    } catch (err) {
      console.error(isEdit ? "Staff update failed:" : "Staff creation failed:", err);
      setFormError(
        err.message ||
          (isEdit ? "Unable to update the staff member." : "Unable to create the staff member.")
      );
      return false;
    } finally {
      setSavingForm(false);
    }
  };

  const openLifecycleConfirmation = (staff, action) => {
    if (
      savingForm ||
      updatingStaffId ||
      !["activate", "deactivate"].includes(action)
    ) {
      return;
    }

    const permitted = action === "activate" ? canActivate : canDeactivate;
    if (!permitted) return;
    if ((action === "activate" && staff.is_active) || (action === "deactivate" && !staff.is_active)) return;

    setActionNotice(null);
    setLifecycleError(null);
    setLifecycleTarget({ staffId: staff.staff_id, name: staff.full_name, action });
  };

  const closeLifecycleConfirmation = useCallback(() => {
    if (updatingStaffId) return;
    setLifecycleTarget(null);
    setLifecycleError(null);
  }, [updatingStaffId]);

  const performLifecycleAction = async () => {
    if (!lifecycleTarget || updatingStaffId) return;

    const { staffId, name, action } = lifecycleTarget;
    const permitted = action === "activate" ? canActivate : canDeactivate;

    if (!permitted) {
      setLifecycleError("Your current workspace cannot perform this operation.");
      return;
    }
    if (!business || !client || !staffId) {
      setLifecycleError("The staff member or workspace could not be identified.");
      return;
    }

    const expectedActiveState = action === "activate";
    const requestUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/staff/${encodeURIComponent(staffId)}/${action}`;

    try {
      setUpdatingStaffId(staffId);
      setLifecycleError(null);
      setActionNotice(null);

      const response = await fetch(requestUrl, getAuthenticatedOptions("POST"));
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(getApiError(data, `Unable to ${action} the staff member.`));
      }

      if (
        data.success !== true ||
        !data.staff ||
        data.staff.staff_id !== staffId ||
        data.staff.is_active !== expectedActiveState
      ) {
        throw new Error("The server returned an invalid staff lifecycle response.");
      }

      const updatedStaff = data.staff;
      setStaffMembers((current) =>
        current.map((item) => item.staff_id === staffId ? updatedStaff : item)
      );
      setLifecycleTarget(null);
      setLifecycleError(null);
      setActionNotice({
        type: "success",
        message: `${name} was ${action === "activate" ? "activated" : "deactivated"} successfully.`,
      });
    } catch (err) {
      console.error(`Staff ${action} failed:`, err);
      setLifecycleError(err.message || `Unable to ${action} the staff member.`);
    } finally {
      setUpdatingStaffId(null);
    }
  };

  useEffect(() => {
    if (!canView) {
      setStaffMembers([]);
      setDepartments([]);
      setError(null);
      setDepartmentError(null);
      setLoading(false);
      setRefreshing(false);
      return;
    }

    fetchDirectory();
  }, [canView, fetchDirectory]);

  const departmentsById = useMemo(
    () => new Map(departments.map((department) => [String(department.department_id), department])),
    [departments]
  );

  const statistics = useMemo(() => {
    const active = staffMembers.filter((staff) => staff.is_active).length;
    return {
      total: staffMembers.length,
      active,
      inactive: staffMembers.length - active,
    };
  }, [staffMembers]);

  const filteredStaff = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();

    return staffMembers
      .filter((staff) => {
        const departmentName = departmentsById.get(String(staff.department_id))?.name || "";
        const matchesSearch =
          !query ||
          String(staff.full_name ?? "").toLowerCase().includes(query) ||
          String(staff.email ?? "").toLowerCase().includes(query) ||
          String(staff.phone ?? "").toLowerCase().includes(query) ||
          formatRole(staff.role).toLowerCase().includes(query) ||
          departmentName.toLowerCase().includes(query);

        const matchesStatus =
          statusFilter === "all" ||
          (statusFilter === "active" && staff.is_active) ||
          (statusFilter === "inactive" && !staff.is_active);

        const matchesRole = roleFilter === "all" || staff.role === roleFilter;
        const matchesDepartment =
          departmentFilter === "all" ||
          String(staff.department_id) === departmentFilter;

        return matchesSearch && matchesStatus && matchesRole && matchesDepartment;
      })
      .sort((a, b) => String(a.full_name ?? "").localeCompare(String(b.full_name ?? "")));
  }, [staffMembers, departmentsById, searchQuery, statusFilter, roleFilter, departmentFilter]);

  const clearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
    setRoleFilter("all");
    setDepartmentFilter("all");
  };

  const hasActiveFilters =
    searchQuery.trim() !== "" ||
    statusFilter !== "all" ||
    roleFilter !== "all" ||
    departmentFilter !== "all";

  const busy = savingForm || Boolean(updatingStaffId);

  if (!canView) {
    return (
      <div className="staffs-page">
        <section className="staffs-access-state" role="status">
          <div className="staffs-empty-icon" aria-hidden="true">♙</div>
          <h2>Staff directory access unavailable</h2>
          <p>
            Your active workspace does not have permission to view the staff directory.
          </p>
        </section>
      </div>
    );
  }

  return (
    <div className="staffs-page">
      <header className="staffs-page-header">
        <div>
          <p className="staffs-eyebrow">PROPERTY OPERATIONS</p>
          <h1>Staff directory</h1>
          <p className="staffs-page-description">
            {isHousekeepingSupervisor
              ? "View the team members assigned to your department."
              : "Manage your property team, staff assignments, and account status."}
          </p>
        </div>

        <div className="staffs-header-actions">
          {canCreate && (
            <button
              type="button"
              className="staffs-create-button"
              onClick={openCreateForm}
              disabled={busy}
            >
              <span aria-hidden="true">＋</span>
              Add staff member
            </button>
          )}
          <button
            type="button"
            className="staffs-refresh-button"
            onClick={() => fetchDirectory({ quiet: true })}
            disabled={loading || refreshing || busy}
          >
            <span className={refreshing ? "staffs-spin" : ""} aria-hidden="true">↻</span>
            {refreshing ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </header>

      {error && (
        <div className="staffs-error-banner" role="alert">
          <span className="staffs-error-icon" aria-hidden="true">!</span>
          <div>
            <strong>Unable to load staff directory</strong>
            <p>{error}</p>
          </div>
          <button
            type="button"
            onClick={() => fetchDirectory()}
            disabled={loading || refreshing}
          >
            Try again
          </button>
        </div>
      )}

      {actionNotice && (
        <div className="staffs-success-banner" role="status">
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

      <section className="staffs-stats-grid" aria-label="Staff statistics">
        <article className="staffs-stat-card">
          <div className="staffs-stat-topline">
            <span className="staffs-stat-icon" aria-hidden="true">♙</span>
            <span className="staffs-stat-kicker">TEAM OVERVIEW</span>
          </div>
          <p>Total staff</p>
          <strong>{loading ? "—" : statistics.total}</strong>
          <span>Staff records in this directory</span>
        </article>

        <article className="staffs-stat-card staffs-stat-card--active">
          <div className="staffs-stat-topline">
            <span className="staffs-stat-icon" aria-hidden="true">✓</span>
            <span className="staffs-stat-kicker">CURRENTLY ACTIVE</span>
          </div>
          <p>Active staff</p>
          <strong>{loading ? "—" : statistics.active}</strong>
          <span>Available staff records</span>
        </article>

        <article className="staffs-stat-card staffs-stat-card--inactive">
          <div className="staffs-stat-topline">
            <span className="staffs-stat-icon" aria-hidden="true">Ⅱ</span>
            <span className="staffs-stat-kicker">INACTIVE RECORDS</span>
          </div>
          <p>Inactive staff</p>
          <strong>{loading ? "—" : statistics.inactive}</strong>
          <span>Records not currently active</span>
        </article>
      </section>

      <section className="staffs-toolbar" aria-label="Staff directory filters">
        <label className="staffs-search">
          <span aria-hidden="true">⌕</span>
          <input
            type="search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Search by name, email, role, or department..."
            aria-label="Search staff"
          />
          {searchQuery && (
            <button
              type="button"
              className="staffs-search-clear"
              onClick={() => setSearchQuery("")}
              aria-label="Clear search"
            >
              ×
            </button>
          )}
        </label>

        <div className="staffs-toolbar-actions">
          <label className="staffs-filter-select">
            <span className="staffs-filter-label">Status</span>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="all">All statuses</option>
              <option value="active">Active</option>
              <option value="inactive">Inactive</option>
            </select>
          </label>

          <label className="staffs-filter-select">
            <span className="staffs-filter-label">Role</span>
            <select value={roleFilter} onChange={(event) => setRoleFilter(event.target.value)}>
              <option value="all">All roles</option>
              {STAFF_ROLES.map((item) => (
                <option key={item.value} value={item.value}>{item.label}</option>
              ))}
            </select>
          </label>

          <label className="staffs-filter-select">
            <span className="staffs-filter-label">Department</span>
            <select
              value={departmentFilter}
              onChange={(event) => setDepartmentFilter(event.target.value)}
              disabled={departments.length === 0}
            >
              <option value="all">All departments</option>
              {departments.map((department) => (
                <option key={department.department_id} value={String(department.department_id)}>
                  {department.name}
                </option>
              ))}
            </select>
          </label>

          {hasActiveFilters && (
            <button type="button" className="staffs-clear-button" onClick={clearFilters}>
              Clear filters
            </button>
          )}
        </div>
      </section>

      {departmentError && (
        <p className="staffs-inline-warning" role="status">
          Department names could not be loaded: {departmentError}
        </p>
      )}

      <div className="staffs-grid-heading">
        <div>
          <p className="staffs-eyebrow">PEOPLE &amp; ASSIGNMENTS</p>
          <h2>{isHousekeepingSupervisor ? "Your department team" : "All staff members"}</h2>
          <p>
            {loading
              ? "Loading staff records..."
              : `${filteredStaff.length} of ${staffMembers.length} staff members shown`}
          </p>
        </div>
        <span className="staffs-grid-hint">Information reflects the active workspace.</span>
      </div>

      {loading ? (
        <div className="staffs-card-grid">
          {Array.from({ length: 6 }).map((_, index) => (
            <StaffCardSkeleton key={index} />
          ))}
        </div>
      ) : !error && filteredStaff.length > 0 ? (
        <div className="staffs-card-grid">
          {filteredStaff.map((staff) => (
            <StaffCard
              key={staff.staff_id}
              staff={staff}
              departmentName={departmentsById.get(String(staff.department_id))?.name}
              canEdit={canEdit}
              canActivate={canActivate}
              canDeactivate={canDeactivate}
              onEdit={openEditForm}
              onLifecycleAction={openLifecycleConfirmation}
              busy={busy}
              updating={updatingStaffId === staff.staff_id}
            />
          ))}
        </div>
      ) : !error ? (
        <section className="staffs-empty-state">
          <div className="staffs-empty-icon" aria-hidden="true">♙</div>
          <p className="staffs-eyebrow">NO MATCHING RECORDS</p>
          <h3>{staffMembers.length === 0 ? "No staff members yet" : "No staff match these filters"}</h3>
          <p>
            {staffMembers.length === 0
              ? "Staff members added to this property will appear here."
              : "Try adjusting your search or filters to find the staff member you are looking for."}
          </p>
          {hasActiveFilters && (
            <button type="button" onClick={clearFilters}>Clear filters</button>
          )}
          {staffMembers.length === 0 && canCreate && (
            <button type="button" onClick={openCreateForm}>Add the first staff member</button>
          )}
        </section>
      ) : null}

      <footer className="staffs-page-footer">
        <span>Staff directory · {client || "Current property"}</span>
        <span>Staff access is governed by your active workspace permissions.</span>
      </footer>

      {formMode && (
        <StaffFormDrawer
          mode={formMode}
          staff={editingStaff}
          departments={departments}
          canUpdate={canUpdate}
          canChangeRole={canChangeRole}
          canAssignDepartment={canAssignDepartment}
          onClose={closeForm}
          onSubmit={saveStaff}
          saving={savingForm}
          error={formError}
        />
      )}

      {lifecycleTarget && (
        <StaffLifecycleDialog
          target={lifecycleTarget}
          onClose={closeLifecycleConfirmation}
          onConfirm={performLifecycleAction}
          saving={Boolean(updatingStaffId)}
          error={lifecycleError}
        />
      )}
    </div>
  );
}
