import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./LocationsPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

const LOCATION_TYPES = [
  { value: "building", label: "Building", symbol: "▦" },
  { value: "floor", label: "Floor", symbol: "▤" },
  { value: "wing", label: "Wing", symbol: "◫" },
  { value: "public_area", label: "Public area", symbol: "◇" },
  { value: "department_area", label: "Department area", symbol: "▥" },
  { value: "facility", label: "Facility", symbol: "⌂" },
  { value: "other", label: "Other", symbol: "◈" },
];

function getLocationType(value) {
  return LOCATION_TYPES.find((type) => type.value === value) ?? {
    value: value || "other",
    label: value ? String(value).replaceAll("_", " ") : "Other",
    symbol: "◈",
  };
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

function getResponseError(data, fallback) {
  if (Array.isArray(data?.detail)) {
    const messages = data.detail
      .map((item) => item?.msg || item?.message)
      .filter(Boolean);
    return messages.join(" ") || fallback;
  }
  return typeof data?.detail === "string" && data.detail.trim()
    ? data.detail
    : fallback;
}

function buildLocationTree(locations) {
  const byId = new Map(locations.map((location) => [location.location_id, location]));
  const childrenByParent = new Map();

  locations.forEach((location) => {
    const parentId = location.parent_location_id;
    if (!parentId || !byId.has(parentId) || parentId === location.location_id) return;
    const children = childrenByParent.get(parentId) ?? [];
    children.push(location);
    childrenByParent.set(parentId, children);
  });

  const sortByName = (items) =>
    [...items].sort((a, b) =>
      String(a.name ?? "").localeCompare(String(b.name ?? ""), undefined, {
        sensitivity: "base",
      })
    );

  const reached = new Set();
  const buildNode = (location, ancestry = new Set()) => {
    const id = location.location_id;
    if (ancestry.has(id)) {
      return { location, children: [], hierarchyIssue: "cycle" };
    }

    reached.add(id);
    const nextAncestry = new Set(ancestry);
    nextAncestry.add(id);
    const children = sortByName(childrenByParent.get(id) ?? []).map((child) =>
      buildNode(child, nextAncestry)
    );

    const hasMissingParent =
      Boolean(location.parent_location_id) &&
      !byId.has(location.parent_location_id);
    const isSelfParent = location.parent_location_id === id;

    return {
      location,
      children,
      hierarchyIssue: hasMissingParent || isSelfParent ? "unlinked" : null,
    };
  };

  const roots = sortByName(
    locations.filter(
      (location) =>
        !location.parent_location_id ||
        !byId.has(location.parent_location_id) ||
        location.parent_location_id === location.location_id
    )
  ).map((location) => buildNode(location));

  // Defensive fallback: valid data always has a root. If imported or legacy data
  // contains a cycle, expose the remaining records instead of hiding them.
  sortByName(locations.filter((location) => !reached.has(location.location_id))).forEach(
    (location) => roots.push(buildNode(location))
  );

  return { roots, byId };
}

function getVisibleTree(tree, locations, searchQuery, statusFilter, typeFilter) {
  const query = searchQuery.trim().toLowerCase();
  const matches = locations.filter((location) => {
    const type = getLocationType(location.location_type).label.toLowerCase();
    const matchesSearch =
      !query ||
      String(location.name ?? "").toLowerCase().includes(query) ||
      String(location.description ?? "").toLowerCase().includes(query) ||
      type.includes(query);
    const matchesStatus =
      statusFilter === "all" ||
      (statusFilter === "active" && location.is_active) ||
      (statusFilter === "inactive" && !location.is_active);
    const matchesType = typeFilter === "all" || location.location_type === typeFilter;
    return matchesSearch && matchesStatus && matchesType;
  });

  const visibleIds = new Set();
  const forcedExpandedIds = new Set();

  matches.forEach((location) => {
    let current = location;
    const visited = new Set();
    while (current && !visited.has(current.location_id)) {
      visited.add(current.location_id);
      visibleIds.add(current.location_id);
      const parentId = current.parent_location_id;
      if (!parentId || !tree.byId.has(parentId)) break;
      forcedExpandedIds.add(parentId);
      current = tree.byId.get(parentId);
    }
  });

  const filterNode = (node) => {
    if (!visibleIds.has(node.location.location_id)) return null;
    return {
      ...node,
      children: node.children.map(filterNode).filter(Boolean),
    };
  };

  return {
    nodes: tree.roots.map(filterNode).filter(Boolean),
    matchCount: matches.length,
    forcedExpandedIds,
  };
}

function collectDescendantIds(locationId, locations) {
  const childrenByParent = new Map();
  locations.forEach((location) => {
    if (!location.parent_location_id) return;
    const children = childrenByParent.get(location.parent_location_id) ?? [];
    children.push(location.location_id);
    childrenByParent.set(location.parent_location_id, children);
  });

  const descendants = new Set();
  const stack = [...(childrenByParent.get(locationId) ?? [])];

  while (stack.length) {
    const currentId = stack.pop();
    if (descendants.has(currentId) || currentId === locationId) continue;
    descendants.add(currentId);
    stack.push(...(childrenByParent.get(currentId) ?? []));
  }

  return descendants;
}

function getLocationPath(locationId, byId) {
  const parts = [];
  const visited = new Set();
  let current = byId.get(locationId);

  while (current && !visited.has(current.location_id)) {
    visited.add(current.location_id);
    parts.push(current.name);
    current = current.parent_location_id
      ? byId.get(current.parent_location_id)
      : null;
  }

  return parts.reverse().join(" / ");
}

function LocationStatusBadge({ isActive }) {
  return (
    <span
      className={`locations-status-badge ${
        isActive ? "locations-status-badge--active" : "locations-status-badge--inactive"
      }`}
    >
      <span className="locations-status-dot" aria-hidden="true" />
      {isActive ? "Active" : "Inactive"}
    </span>
  );
}

function LocationTreeNode({
  node,
  depth,
  expandedIds,
  forcedExpandedIds,
  selectedLocationId,
  onToggle,
  onSelect,
}) {
  const { location, children, hierarchyIssue } = node;
  const hasChildren = children.length > 0;
  const isExpanded = forcedExpandedIds.has(location.location_id) || expandedIds.has(location.location_id);
  const type = getLocationType(location.location_type);

  return (
    <div className="locations-tree-node">
      <div
        className={`locations-tree-row ${
          selectedLocationId === location.location_id ? "locations-tree-row--selected" : ""
        }`}
        style={{ "--location-depth": depth }}
      >
        <button
          type="button"
          className={`locations-tree-toggle ${hasChildren ? "" : "locations-tree-toggle--empty"}`}
          onClick={() => hasChildren && onToggle(location.location_id)}
          disabled={!hasChildren}
          aria-label={
            hasChildren
              ? `${isExpanded ? "Collapse" : "Expand"} ${location.name}`
              : `${location.name} has no visible children`
          }
          aria-expanded={hasChildren ? isExpanded : undefined}
        >
          {hasChildren ? (isExpanded ? "⌄" : "›") : "·"}
        </button>

        <button
          type="button"
          className="locations-tree-main"
          onClick={() => onSelect(location)}
          aria-label={`View ${location.name} details`}
        >
          <span className="locations-type-icon" aria-hidden="true">{type.symbol}</span>
          <span className="locations-tree-copy">
            <span className="locations-tree-name-line">
              <strong>{location.name}</strong>
              {hierarchyIssue && (
                <span className="locations-hierarchy-warning" title="This record has an incomplete or inconsistent parent relationship">
                  Unlinked
                </span>
              )}
            </span>
            <span className="locations-tree-subtitle">
              {type.label}
              {hasChildren ? ` · ${children.length} ${children.length === 1 ? "child" : "children"}` : " · No child locations"}
            </span>
          </span>
        </button>

        <span className="locations-tree-status">
          <LocationStatusBadge isActive={location.is_active} />
        </span>
        <button
          type="button"
          className="locations-row-view"
          onClick={() => onSelect(location)}
        >
          Details <span aria-hidden="true">↗</span>
        </button>
      </div>

      {hasChildren && isExpanded && (
        <div className="locations-tree-children" role="group" aria-label={`Children of ${location.name}`}>
          {children.map((child) => (
            <LocationTreeNode
              key={child.location.location_id}
              node={child}
              depth={depth + 1}
              expandedIds={expandedIds}
              forcedExpandedIds={forcedExpandedIds}
              selectedLocationId={selectedLocationId}
              onToggle={onToggle}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function LocationFormDrawer({
  mode,
  location,
  locations,
  onClose,
  onSubmit,
  saving,
  error,
  onClearError,
}) {
  const isEdit = mode === "edit";
  const [name, setName] = useState(location?.name ?? "");
  const [locationType, setLocationType] = useState(location?.location_type ?? "building");
  const [parentLocationId, setParentLocationId] = useState(
    location?.parent_location_id ?? ""
  );
  const [description, setDescription] = useState(location?.description ?? "");
  const [fieldErrors, setFieldErrors] = useState({});

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape" && !saving) onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, saving]);

  const locationIndex = useMemo(
    () => new Map(locations.map((item) => [item.location_id, item])),
    [locations]
  );
  const excludedIds = useMemo(() => {
    if (!isEdit || !location?.location_id) return new Set();
    const result = collectDescendantIds(location.location_id, locations);
    result.add(location.location_id);
    return result;
  }, [isEdit, location?.location_id, locations]);

  const parentOptions = useMemo(() => {
    const eligible = locations.filter(
      (item) => item.is_active && !excludedIds.has(item.location_id)
    );
    const currentParent = isEdit && location?.parent_location_id
      ? locationIndex.get(location.parent_location_id)
      : null;
    if (currentParent && !eligible.some((item) => item.location_id === currentParent.location_id)) {
      eligible.push(currentParent);
    }

    return eligible.sort((a, b) =>
      getLocationPath(a.location_id, locationIndex).localeCompare(
        getLocationPath(b.location_id, locationIndex),
        undefined,
        { sensitivity: "base" }
      )
    );
  }, [locations, excludedIds, isEdit, location?.parent_location_id, locationIndex]);

  const normalizedName = name.trim();
  const normalizedDescription = description.trim() || null;
  const currentParentId = location?.parent_location_id ?? "";
  const hasChanges = !isEdit ||
    normalizedName !== (location?.name ?? "") ||
    locationType !== location?.location_type ||
    parentLocationId !== currentParentId ||
    normalizedDescription !== (location?.description ?? null);

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (saving) return;

    const nextErrors = {};
    if (!normalizedName) nextErrors.name = "Location name cannot be empty.";
    if (!LOCATION_TYPES.some((type) => type.value === locationType)) {
      nextErrors.locationType = "Choose a valid location type.";
    }
    if (parentLocationId && excludedIds.has(parentLocationId)) {
      nextErrors.parentLocationId = "A location cannot be placed under itself or one of its descendants.";
    }

    setFieldErrors(nextErrors);
    if (Object.keys(nextErrors).length) return;

    if (isEdit) {
      const payload = {};
      if (normalizedName !== (location?.name ?? "")) payload.name = normalizedName;
      if (locationType !== location?.location_type) payload.location_type = locationType;
      if (parentLocationId !== currentParentId) {
        payload.parent_location_id = parentLocationId || null;
      }
      if (normalizedDescription !== (location?.description ?? null)) {
        payload.description = normalizedDescription;
      }
      if (!Object.keys(payload).length) return;
      await onSubmit(payload);
      return;
    }

    await onSubmit({
      name: normalizedName,
      location_type: locationType,
      parent_location_id: parentLocationId || null,
      description: normalizedDescription,
    });
  };

  return (
    <div
      className="locations-drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <aside
        className="locations-form-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="locations-form-title"
      >
        <header className="locations-drawer-header">
          <div>
            <p className="locations-eyebrow">{isEdit ? "LOCATION SETTINGS" : "PROPERTY STRUCTURE"}</p>
            <h2 id="locations-form-title">{isEdit ? "Edit location" : "Create location"}</h2>
            <p>
              {isEdit
                ? "Update its identity, type, description, or place in the hierarchy."
                : "Add a space to your property and optionally place it under a parent location."}
            </p>
          </div>
          <button
            type="button"
            className="locations-drawer-close"
            onClick={onClose}
            disabled={saving}
            aria-label="Close location form"
          >
            ×
          </button>
        </header>

        <form className="locations-form" onSubmit={handleSubmit} noValidate>
          {error && (
            <div className="locations-form-error" role="alert">
              <span aria-hidden="true">!</span>
              <p>{error}</p>
            </div>
          )}

          <section className="locations-form-section">
            <div className="locations-form-section-heading">
              <span className="locations-form-section-icon" aria-hidden="true">⌂</span>
              <div>
                <h3>Location information</h3>
                <p>Give this space a clear name and classification.</p>
              </div>
            </div>

            <label className="locations-field">
              <span>Location name <i aria-hidden="true">*</i></span>
              <input
                type="text"
                value={name}
                onChange={(event) => {
                  setName(event.target.value);
                  setFieldErrors((current) => ({ ...current, name: "" }));
                  onClearError();
                }}
                placeholder="e.g. Main Building"
                autoComplete="off"
                autoFocus
                disabled={saving}
                aria-invalid={Boolean(fieldErrors.name)}
              />
              {fieldErrors.name && <small className="locations-field-error">{fieldErrors.name}</small>}
            </label>

            <label className="locations-field">
              <span>Location type <i aria-hidden="true">*</i></span>
              <select
                value={locationType}
                onChange={(event) => {
                  setLocationType(event.target.value);
                  setFieldErrors((current) => ({ ...current, locationType: "" }));
                  onClearError();
                }}
                disabled={saving}
                aria-invalid={Boolean(fieldErrors.locationType)}
              >
                {LOCATION_TYPES.map((type) => (
                  <option key={type.value} value={type.value}>{type.label}</option>
                ))}
              </select>
              {fieldErrors.locationType && <small className="locations-field-error">{fieldErrors.locationType}</small>}
            </label>

            <label className="locations-field">
              <span>Parent location <em>Optional</em></span>
              <select
                value={parentLocationId}
                onChange={(event) => {
                  setParentLocationId(event.target.value);
                  setFieldErrors((current) => ({ ...current, parentLocationId: "" }));
                  onClearError();
                }}
                disabled={saving}
                aria-invalid={Boolean(fieldErrors.parentLocationId)}
              >
                <option value="">No parent — top-level location</option>
                {parentOptions.map((item) => {
                  const isExistingInactiveParent =
                    item.location_id === currentParentId && !item.is_active;
                  return (
                    <option
                      key={item.location_id}
                      value={item.location_id}
                      disabled={!item.is_active}
                    >
                      {getLocationPath(item.location_id, locationIndex)}
                      {isExistingInactiveParent ? " (inactive — existing parent)" : ""}
                    </option>
                  );
                })}
              </select>
              <small>
                Choose an active parent to nest this location. Leave unselected to create a top-level location.
              </small>
              {fieldErrors.parentLocationId && <small className="locations-field-error">{fieldErrors.parentLocationId}</small>}
            </label>

            <label className="locations-field">
              <span>Description <em>Optional</em></span>
              <textarea
                value={description}
                onChange={(event) => {
                  setDescription(event.target.value);
                  onClearError();
                }}
                placeholder="Add context about this space, its purpose, or where it is located..."
                rows={4}
                disabled={saving}
              />
              <small>
                {isEdit
                  ? "Leave this empty to clear the existing description."
                  : "A short description helps staff understand the purpose of this location."}
              </small>
            </label>
          </section>

          <div className="locations-form-footer">
            <button type="button" className="locations-button locations-button--secondary" onClick={onClose} disabled={saving}>
              Cancel
            </button>
            <button type="submit" className="locations-button locations-button--primary" disabled={saving || !hasChanges}>
              {saving ? <><span className="locations-button-spinner" aria-hidden="true" /> Saving...</> : isEdit ? "Save changes" : "Create location"}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
}

function LocationDetailsDrawer({
  location,
  locations,
  canUpdate,
  canActivate,
  canDeactivate,
  onClose,
  onEdit,
  onLifecycleAction,
}) {
  useEffect(() => {
    const handleKeyDown = (event) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  const byId = useMemo(
    () => new Map(locations.map((item) => [item.location_id, item])),
    [locations]
  );
  const parent = location.parent_location_id ? byId.get(location.parent_location_id) : null;
  const children = locations.filter((item) => item.parent_location_id === location.location_id);
  const type = getLocationType(location.location_type);
  const canChangeLifecycle = location.is_active ? canDeactivate : canActivate;

  return (
    <div
      className="locations-drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside className="locations-details-drawer" role="dialog" aria-modal="true" aria-labelledby="locations-details-title">
        <header className="locations-drawer-header">
          <div>
            <p className="locations-eyebrow">LOCATION OVERVIEW</p>
            <h2 id="locations-details-title">Location details</h2>
            <p>Review its place in the property hierarchy and current status.</p>
          </div>
          <button type="button" className="locations-drawer-close" onClick={onClose} aria-label="Close location details">×</button>
        </header>

        <div className="locations-details-content">
          <div className="locations-detail-hero">
            <span className="locations-detail-type-icon" aria-hidden="true">{type.symbol}</span>
            <div>
              <p className="locations-eyebrow">{type.label.toUpperCase()}</p>
              <h3>{location.name}</h3>
              <LocationStatusBadge isActive={location.is_active} />
            </div>
          </div>

          <section className="locations-detail-section">
            <h3>Hierarchy</h3>
            <div className="locations-detail-hierarchy">
              <span className="locations-detail-label">Parent location</span>
              <strong>{parent?.name ?? "Top-level location"}</strong>
              {parent && <small>{getLocationPath(parent.location_id, byId)}</small>}
              <span className="locations-detail-divider" />
              <span className="locations-detail-label">Direct child locations</span>
              <strong>{children.length}</strong>
              {children.length > 0 && (
                <div className="locations-child-chips">
                  {children.slice(0, 8).map((child) => <span key={child.location_id}>{child.name}</span>)}
                  {children.length > 8 && <span>+{children.length - 8} more</span>}
                </div>
              )}
            </div>
          </section>

          <section className="locations-detail-section">
            <h3>Description</h3>
            <p className="locations-detail-description">
              {location.description || "No description has been added for this location."}
            </p>
          </section>

          <section className="locations-detail-section">
            <h3>Record information</h3>
            <div className="locations-detail-meta-grid">
              <div><span>Created</span><strong>{formatDate(location.created_at)}</strong></div>
              <div><span>Last updated</span><strong>{formatDate(location.updated_at)}</strong></div>
              <div className="locations-detail-id"><span>Location ID</span><strong title={location.location_id}>{location.location_id}</strong></div>
            </div>
          </section>
        </div>

        {(canUpdate || canChangeLifecycle) && (
          <footer className="locations-details-footer">
            {canUpdate && (
              <button type="button" className="locations-button locations-button--secondary" onClick={() => onEdit(location)}>
                <span aria-hidden="true">✎</span> Edit location
              </button>
            )}
            {canChangeLifecycle && (
              <button
                type="button"
                className={`locations-button ${location.is_active ? "locations-button--danger-ghost" : "locations-button--success"}`}
                onClick={() => onLifecycleAction(location, location.is_active ? "deactivate" : "activate")}
              >
                {location.is_active ? "Deactivate" : "Activate"}
              </button>
            )}
          </footer>
        )}
      </aside>
    </div>
  );
}

function LocationLifecycleDialog({ target, onClose, onConfirm, saving, error }) {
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
      className="locations-confirm-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <section className="locations-confirm-dialog" role="alertdialog" aria-modal="true" aria-labelledby="locations-confirm-title" aria-describedby="locations-confirm-description">
        <div className={`locations-confirm-icon ${isActivate ? "locations-confirm-icon--activate" : "locations-confirm-icon--deactivate"}`} aria-hidden="true">
          {isActivate ? "↗" : "!"}
        </div>
        <p className="locations-eyebrow">LOCATION LIFECYCLE</p>
        <h2 id="locations-confirm-title">{actionLabel} location?</h2>
        <p id="locations-confirm-description" className="locations-confirm-description">
          Are you sure you want to {target.action} <strong>{target.name}</strong>?
          {isActivate
            ? " It will become active again. Its parent hierarchy must also be active."
            : " Active child locations must be moved or deactivated before this location can be deactivated."}
        </p>
        {error && <div className="locations-confirm-error" role="alert"><span aria-hidden="true">!</span><p>{error}</p></div>}
        <div className="locations-confirm-actions">
          <button type="button" className="locations-button locations-button--secondary" onClick={onClose} disabled={saving}>Cancel</button>
          <button type="button" className={`locations-button ${isActivate ? "locations-button--success" : "locations-button--danger"}`} onClick={onConfirm} disabled={saving}>
            {saving ? <><span className="locations-button-spinner" aria-hidden="true" /> Updating...</> : `${actionLabel} location`}
          </button>
        </div>
      </section>
    </div>
  );
}

function LocationTreeSkeleton() {
  return (
    <div className="locations-tree-skeleton" aria-hidden="true">
      {Array.from({ length: 6 }).map((_, index) => (
        <div className="locations-skeleton-row" key={index}>
          <span className="locations-skeleton-icon" />
          <span className="locations-skeleton-copy" />
          <span className="locations-skeleton-status" />
        </div>
      ))}
    </div>
  );
}

export default function LocationsPanel({ association }) {
  const business = association?.business_id;
  const client = association?.client_id;

  const [locations, setLocations] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [typeFilter, setTypeFilter] = useState("all");
  const [expandedIds, setExpandedIds] = useState(() => new Set());
  const [selectedLocationId, setSelectedLocationId] = useState(null);

  const [formMode, setFormMode] = useState(null);
  const [editingLocation, setEditingLocation] = useState(null);
  const [savingForm, setSavingForm] = useState(false);
  const [formError, setFormError] = useState(null);
  const [actionNotice, setActionNotice] = useState(null);

  const [lifecycleTarget, setLifecycleTarget] = useState(null);
  const [lifecycleError, setLifecycleError] = useState(null);
  const [updatingLocationId, setUpdatingLocationId] = useState(null);
  const requestSequence = useRef(0);

  const canView = hasPermission(association, "location.view");
  const canCreate = hasPermission(association, "location.create");
  const canUpdate = hasPermission(association, "location.update");
  const canActivate = hasPermission(association, "location.activate");
  const canDeactivate = hasPermission(association, "location.deactivate");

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

  const fetchLocations = useCallback(
    async ({ quiet = false } = {}) => {
      const requestId = ++requestSequence.current;
      if (!business || !client || !association) {
        setLocations([]);
        setError("Workspace information is missing. Refresh the page and try again.");
        setLoading(false);
        setRefreshing(false);
        return;
      }

      if (!quiet) {
        setLoading(true);
        setLocations([]);
      } else {
        setRefreshing(true);
      }

      try {
        const response = await fetch(
          `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/locations`,
          getAuthenticatedOptions("GET")
        );
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(getResponseError(data, "Failed to fetch locations."));
        }
        if (data.success !== true || !Array.isArray(data.locations)) {
          throw new Error("The server returned an invalid location collection response.");
        }
        if (requestId !== requestSequence.current) return;

        setLocations(data.locations);
        setError(null);
      } catch (err) {
        if (requestId !== requestSequence.current) return;
        console.error("Failed to fetch locations:", err);
        setError(err.message || "Unable to load location information.");
      } finally {
        if (requestId === requestSequence.current) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    },
    [business, client, association, getAuthenticatedOptions]
  );

  const openCreateForm = () => {
    if (!canCreate || savingForm || updatingLocationId) return;
    setSelectedLocationId(null);
    setEditingLocation(null);
    setFormError(null);
    setActionNotice(null);
    setFormMode("create");
  };

  const openEditForm = (location) => {
    if (!canUpdate || savingForm || updatingLocationId) return;
    setSelectedLocationId(null);
    setEditingLocation(location);
    setFormError(null);
    setActionNotice(null);
    setFormMode("edit");
  };

  const closeForm = useCallback(() => {
    if (savingForm) return;
    setFormMode(null);
    setEditingLocation(null);
    setFormError(null);
  }, [savingForm]);

  const saveLocation = async (payload) => {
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

    const locationId = editingLocation?.location_id;
    if (isEdit && !locationId) {
      setFormError("The location to update could not be identified.");
      return;
    }

    const collectionUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/locations`;
    const requestUrl = isEdit
      ? `${collectionUrl}/${encodeURIComponent(locationId)}`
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
          getResponseError(data, isEdit ? "Unable to update the location." : "Unable to create the location.")
        );
      }
      if (
        data.success !== true ||
        !data.location ||
        !data.location.location_id ||
        (isEdit && data.location.location_id !== locationId)
      ) {
        throw new Error("The server returned an invalid location response.");
      }

      const savedLocation = data.location;
      setLocations((current) => {
        if (isEdit) {
          return current.map((item) =>
            item.location_id === savedLocation.location_id ? savedLocation : item
          );
        }
        return [savedLocation, ...current.filter(
          (item) => item.location_id !== savedLocation.location_id
        )];
      });
      setActionNotice({
        type: "success",
        message: `${savedLocation.name} was ${isEdit ? "updated" : "created"} successfully.`,
      });
      setFormMode(null);
      setEditingLocation(null);
      setFormError(null);
    } catch (err) {
      console.error(isEdit ? "Location update failed:" : "Location creation failed:", err);
      setFormError(err.message || (isEdit ? "Unable to update the location." : "Unable to create the location."));
    } finally {
      setSavingForm(false);
    }
  };

  const openLifecycleConfirmation = (location, action) => {
    if (
      savingForm ||
      updatingLocationId ||
      !["activate", "deactivate"].includes(action)
    ) return;

    const permitted = action === "activate" ? canActivate : canDeactivate;
    if (!permitted) return;
    if ((action === "activate" && location.is_active) || (action === "deactivate" && !location.is_active)) return;

    setSelectedLocationId(null);
    setActionNotice(null);
    setLifecycleError(null);
    setLifecycleTarget({
      locationId: location.location_id,
      name: location.name,
      action,
    });
  };

  const closeLifecycleConfirmation = useCallback(() => {
    if (updatingLocationId) return;
    setLifecycleTarget(null);
    setLifecycleError(null);
  }, [updatingLocationId]);

  const performLifecycleAction = async () => {
    if (!lifecycleTarget || updatingLocationId) return;
    const { locationId, name, action } = lifecycleTarget;
    const permitted = action === "activate" ? canActivate : canDeactivate;

    if (!permitted) {
      setLifecycleError("Your current workspace cannot perform this operation.");
      return;
    }
    if (!business || !client || !locationId) {
      setLifecycleError("The location or workspace could not be identified.");
      return;
    }

    const expectedActiveState = action === "activate";
    const requestUrl = `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/locations/${encodeURIComponent(locationId)}/${action}`;

    try {
      setUpdatingLocationId(locationId);
      setLifecycleError(null);
      setActionNotice(null);
      const response = await fetch(requestUrl, getAuthenticatedOptions("POST"));
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(getResponseError(data, `Unable to ${action} the location.`));
      }
      if (
        data.success !== true ||
        !data.location ||
        data.location.location_id !== locationId ||
        data.location.is_active !== expectedActiveState
      ) {
        throw new Error("The server returned an invalid location lifecycle response.");
      }

      const updatedLocation = data.location;
      setLocations((current) => current.map((item) =>
        item.location_id === locationId ? updatedLocation : item
      ));
      setLifecycleTarget(null);
      setLifecycleError(null);
      setActionNotice({
        type: "success",
        message: `${name} was ${action === "activate" ? "activated" : "deactivated"} successfully.`,
      });
    } catch (err) {
      console.error(`Location ${action} failed:`, err);
      setLifecycleError(err.message || `Unable to ${action} the location.`);
    } finally {
      setUpdatingLocationId(null);
    }
  };

  useEffect(() => {
    if (!canView) {
      requestSequence.current += 1;
      setLocations([]);
      setError(null);
      setLoading(false);
      setRefreshing(false);
      setSelectedLocationId(null);
      return;
    }
    fetchLocations();
  }, [canView, fetchLocations]);

  const tree = useMemo(() => buildLocationTree(locations), [locations]);
  const filteredTree = useMemo(
    () => getVisibleTree(tree, locations, searchQuery, statusFilter, typeFilter),
    [tree, locations, searchQuery, statusFilter, typeFilter]
  );

  useEffect(() => {
    const expandableIds = new Set();
    const visit = (nodes) => nodes.forEach((node) => {
      if (node.children.length) expandableIds.add(node.location.location_id);
      visit(node.children);
    });
    visit(tree.roots);
    setExpandedIds(expandableIds);
  }, [tree]);

  const statistics = useMemo(() => {
    const active = locations.filter((location) => location.is_active).length;
    const topLevel = locations.filter(
      (location) => !location.parent_location_id || !tree.byId.has(location.parent_location_id)
    ).length;
    return {
      total: locations.length,
      active,
      inactive: locations.length - active,
      topLevel,
    };
  }, [locations, tree.byId]);

  const selectedLocation = selectedLocationId
    ? locations.find((location) => location.location_id === selectedLocationId) ?? null
    : null;

  const clearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
    setTypeFilter("all");
  };

  const hasActiveFilters =
    searchQuery.trim() !== "" || statusFilter !== "all" || typeFilter !== "all";

  const toggleExpanded = (locationId) => {
    setExpandedIds((current) => {
      const next = new Set(current);
      if (next.has(locationId)) next.delete(locationId);
      else next.add(locationId);
      return next;
    });
  };

  if (!canView) {
    return (
      <div className="locations-page">
        <section className="locations-access-state" role="status">
          <div className="locations-access-icon" aria-hidden="true">⌂</div>
          <p className="locations-eyebrow">WORKSPACE ACCESS</p>
          <h2>Location access unavailable</h2>
          <p>Your current workspace does not have permission to view locations.</p>
        </section>
      </div>
    );
  }

  return (
    <div className="locations-page">
      <header className="locations-page-header">
        <div>
          <p className="locations-eyebrow">PROPERTY OPERATIONS</p>
          <h1>Locations</h1>
          <p className="locations-page-description">
            Map the spaces across your property and keep their hierarchy organized.
          </p>
        </div>
        <div className="locations-header-actions">
          {canCreate && (
            <button
              type="button"
              className="locations-button locations-button--primary locations-create-button"
              onClick={openCreateForm}
              disabled={savingForm || Boolean(updatingLocationId)}
            >
              <span aria-hidden="true">＋</span> Add location
            </button>
          )}
          <button
            type="button"
            className="locations-button locations-button--secondary locations-refresh-button"
            onClick={() => fetchLocations({ quiet: true })}
            disabled={loading || refreshing || savingForm || Boolean(updatingLocationId)}
          >
            <span className={refreshing ? "locations-spin" : ""} aria-hidden="true">↻</span>
            {refreshing ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </header>

      {actionNotice && (
        <div className={`locations-notice locations-notice--${actionNotice.type}`} role="status">
          <span className="locations-notice-icon" aria-hidden="true">✓</span>
          <p>{actionNotice.message}</p>
          <button type="button" onClick={() => setActionNotice(null)} aria-label="Dismiss notification">×</button>
        </div>
      )}

      {error && (
        <div className="locations-page-error" role="alert">
          <span aria-hidden="true">!</span>
          <p>{error}</p>
          <button type="button" onClick={() => fetchLocations()} disabled={loading}>Try again</button>
        </div>
      )}

      <section className="locations-stat-grid" aria-label="Location summary">
        <article className="locations-stat-card locations-stat-card--total">
          <span className="locations-stat-icon" aria-hidden="true">⌂</span>
          <div><span>Total locations</span><strong>{statistics.total}</strong><small>Across this property</small></div>
        </article>
        <article className="locations-stat-card locations-stat-card--active">
          <span className="locations-stat-icon" aria-hidden="true">✓</span>
          <div><span>Active</span><strong>{statistics.active}</strong><small>Available locations</small></div>
        </article>
        <article className="locations-stat-card locations-stat-card--inactive">
          <span className="locations-stat-icon" aria-hidden="true">Ⅱ</span>
          <div><span>Inactive</span><strong>{statistics.inactive}</strong><small>Currently unavailable</small></div>
        </article>
        <article className="locations-stat-card locations-stat-card--roots">
          <span className="locations-stat-icon" aria-hidden="true">⌘</span>
          <div><span>Top-level spaces</span><strong>{statistics.topLevel}</strong><small>Primary hierarchy nodes</small></div>
        </article>
      </section>

      <section className="locations-explorer-card">
        <div className="locations-explorer-heading">
          <div>
            <p className="locations-eyebrow">YOUR PROPERTY</p>
            <h2>Location directory</h2>
            <p>
              {loading
                ? "Loading your property structure..."
                : hasActiveFilters
                ? `${filteredTree.matchCount} matching ${filteredTree.matchCount === 1 ? "location" : "locations"} · parent context is retained`
                : `${locations.length} ${locations.length === 1 ? "location" : "locations"} in your property hierarchy`}
            </p>
          </div>
          <div className="locations-explorer-heading-note">
            <span className="locations-heading-note-icon" aria-hidden="true">⌘</span>
            <span>Parent-child hierarchy</span>
          </div>
        </div>

        <div className="locations-toolbar">
          <label className="locations-search-field">
            <span aria-hidden="true">⌕</span>
            <input
              type="search"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              placeholder="Search locations by name, type, or description..."
              aria-label="Search locations"
            />
            {searchQuery && <button type="button" onClick={() => setSearchQuery("")} aria-label="Clear search">×</button>}
          </label>
          <div className="locations-filter-group">
            <label className="locations-filter-select">
              <span>Status</span>
              <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)} aria-label="Filter by status">
                <option value="all">All statuses</option>
                <option value="active">Active</option>
                <option value="inactive">Inactive</option>
              </select>
            </label>
            <label className="locations-filter-select">
              <span>Type</span>
              <select value={typeFilter} onChange={(event) => setTypeFilter(event.target.value)} aria-label="Filter by location type">
                <option value="all">All types</option>
                {LOCATION_TYPES.map((type) => <option key={type.value} value={type.value}>{type.label}</option>)}
              </select>
            </label>
            {hasActiveFilters && (
              <button type="button" className="locations-clear-filters" onClick={clearFilters}>Clear filters</button>
            )}
          </div>
        </div>

        <div className="locations-tree-header">
          <span>LOCATION / HIERARCHY</span>
          <span>STATUS</span>
          <span aria-hidden="true" />
        </div>

        {loading && locations.length === 0 && <LocationTreeSkeleton />}

        {!loading && locations.length === 0 && !error && (
          <section className="locations-empty-state">
            <div className="locations-empty-icon" aria-hidden="true">⌂</div>
            <p className="locations-eyebrow">GETTING STARTED</p>
            <h3>No locations configured yet</h3>
            <p>Create your first location to start building a structured view of your property.</p>
            {canCreate && <button type="button" className="locations-button locations-button--primary" onClick={openCreateForm}>＋ Add your first location</button>}
          </section>
        )}

        {!loading && locations.length > 0 && filteredTree.matchCount === 0 && (
          <section className="locations-empty-state locations-empty-state--compact">
            <div className="locations-empty-icon" aria-hidden="true">⌕</div>
            <h3>No matching locations</h3>
            <p>Try a different search, status, or location type.</p>
            <button type="button" className="locations-clear-filters" onClick={clearFilters}>Clear filters</button>
          </section>
        )}

        {filteredTree.nodes.length > 0 && (
          <div className="locations-tree" role="tree" aria-label="Property locations">
            {filteredTree.nodes.map((node) => (
              <LocationTreeNode
                key={node.location.location_id}
                node={node}
                depth={0}
                expandedIds={expandedIds}
                forcedExpandedIds={filteredTree.forcedExpandedIds}
                selectedLocationId={selectedLocationId}
                onToggle={toggleExpanded}
                onSelect={(location) => setSelectedLocationId(location.location_id)}
              />
            ))}
          </div>
        )}

        <footer className="locations-explorer-footer">
          <span>Location data is scoped to your active workspace.</span>
          <span>{refreshing ? "Synchronizing..." : "Data synchronized on refresh"}</span>
        </footer>
      </section>

      {formMode && (
        <LocationFormDrawer
          mode={formMode}
          location={editingLocation}
          locations={locations}
          onClose={closeForm}
          onSubmit={saveLocation}
          saving={savingForm}
          error={formError}
          onClearError={() => setFormError(null)}
        />
      )}

      {selectedLocation && (
        <LocationDetailsDrawer
          location={selectedLocation}
          locations={locations}
          canUpdate={canUpdate}
          canActivate={canActivate}
          canDeactivate={canDeactivate}
          onClose={() => setSelectedLocationId(null)}
          onEdit={openEditForm}
          onLifecycleAction={openLifecycleConfirmation}
        />
      )}

      {lifecycleTarget && (
        <LocationLifecycleDialog
          target={lifecycleTarget}
          onClose={closeLifecycleConfirmation}
          onConfirm={performLifecycleAction}
          saving={updatingLocationId === lifecycleTarget.locationId}
          error={lifecycleError}
        />
      )}
    </div>
  );
}
