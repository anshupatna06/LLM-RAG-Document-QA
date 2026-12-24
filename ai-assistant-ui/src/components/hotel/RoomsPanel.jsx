
import { useCallback, useEffect, useMemo, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import "./RoomsPanel.css";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

function getStatusValue(value) {
  if (value && typeof value === "object" && "value" in value) {
    return value.value;
  }

  return value ?? "unknown";
}

function formatStatus(value) {
  return String(getStatusValue(value))
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function statusClass(value) {
  return String(getStatusValue(value))
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-");
}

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


function getResponseError(data, fallback) {
  if (Array.isArray(data?.detail)) {
    const messages = data.detail
      .map((item) => item?.msg || item?.message)
      .filter(Boolean);

    return messages.join(" ") || fallback;
  }

  return typeof data?.detail === "string" &&
    data.detail.trim()
    ? data.detail
    : fallback;
}

function StatusBadge({ label, value, dimension }) {
  return (
    <div className="rooms-status-row">
      <span className="rooms-status-label">{label}</span>

      <span
        className={[
          "rooms-status-badge",
          `rooms-status-badge--${dimension}`,
          `rooms-status-badge--${statusClass(value)}`,
        ].join(" ")}
      >
        <span className="rooms-status-dot" />
        {formatStatus(value)}
      </span>
    </div>
  );
}





function RoomStatusEditor({
  label,
  value,
  dimension,
  options,
  canEdit,
  onSave,
  saving,
  busy,
}) {
  const currentValue = getStatusValue(value);
  const [draft, setDraft] = useState(currentValue);

  useEffect(() => {
    setDraft(currentValue);
  }, [currentValue]);

  if (!canEdit) {
    return (
      <StatusBadge
        label={label}
        value={value}
        dimension={dimension}
      />
    );
  }

  const handleSubmit = (event) => {
    event.preventDefault();

    if (busy || saving || draft === currentValue) return;

    onSave(draft);
  };

  return (
    <div className="rooms-editable-status">
      <StatusBadge
        label={label}
        value={value}
        dimension={dimension}
      />

      <form
        className="rooms-status-edit-form"
        onSubmit={handleSubmit}
      >
        <select
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          disabled={busy || saving}
          aria-label={`Update ${label.toLowerCase()}`}
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>

        <button
          type="submit"
          disabled={busy || saving || draft === currentValue}
        >
          {saving ? "Saving..." : "Update"}
        </button>
      </form>
    </div>
  );
}




function RoomAvailabilityEditor({
  room,
  canEdit,
  onSave,
  saving,
  busy,
}) {
  const currentStatus = getStatusValue(
    room.availability_status
  );

  const [draftStatus, setDraftStatus] =
    useState(currentStatus);

  const [reason, setReason] = useState(
    room.out_of_order_reason || ""
  );

  useEffect(() => {
    setDraftStatus(currentStatus);
    setReason(room.out_of_order_reason || "");
  }, [
    room.room_id,
    currentStatus,
    room.out_of_order_reason,
  ]);

  if (!canEdit) {
    return (
      <StatusBadge
        label="Availability"
        value={room.availability_status}
        dimension="availability"
      />
    );
  }

  const requiresReason = draftStatus === "out_of_order";

  const reasonChanged =
    requiresReason &&
    reason.trim() !== (room.out_of_order_reason || "");

  const hasChanged =
    draftStatus !== currentStatus || reasonChanged;

  const handleSubmit = (event) => {
    event.preventDefault();

    if (
      busy ||
      saving ||
      !hasChanged ||
      (requiresReason && !reason.trim())
    ) {
      return;
    }

    onSave({
      availability_status: draftStatus,
      out_of_order_reason: requiresReason
        ? reason.trim()
        : null,
    });
  };

  return (
    <div className="rooms-editable-status">
      <StatusBadge
        label="Availability"
        value={room.availability_status}
        dimension="availability"
      />

      <form
        className="rooms-status-edit-form rooms-availability-form"
        onSubmit={handleSubmit}
      >
        <select
          value={draftStatus}
          onChange={(event) =>
            setDraftStatus(event.target.value)
          }
          disabled={busy || saving}
          aria-label="Update availability"
        >
          <option value="available">Available</option>
          <option value="out_of_order">Out of Order</option>
        </select>

        {requiresReason && (
          <textarea
            value={reason}
            onChange={(event) =>
              setReason(event.target.value)
            }
            placeholder="Enter the reason for marking this room out of order..."
            maxLength={500}
            rows={3}
            required
            disabled={busy || saving}
          />
        )}

        <button
          type="submit"
          disabled={
            busy ||
            saving ||
            !hasChanged ||
            (requiresReason && !reason.trim())
          }
        >
          {saving ? "Saving..." : "Update availability"}
        </button>
      </form>
    </div>
  );
}



function RoomCreateDialog({
  locations,
  locationsLoading,
  locationsError,
  canViewLocations,
  onRetryLocations,
  onClose,
  onCreate,
  saving,
  error,
}) {
  const [roomNumber, setRoomNumber] = useState("");
  const [locationId, setLocationId] = useState("");

  const [occupancyStatus, setOccupancyStatus] =
    useState("vacant");

  const [housekeepingStatus, setHousekeepingStatus] =
    useState("dirty");

  const [availabilityStatus, setAvailabilityStatus] =
    useState("available");

  const [reason, setReason] = useState("");

  const requiresReason =
    availabilityStatus === "out_of_order";

  function handleSubmit(event) {
    event.preventDefault();

    const normalizedRoomNumber = roomNumber.trim();

    if (!normalizedRoomNumber) return;

    if (requiresReason && !reason.trim()) return;

    const payload = {
      room_number: normalizedRoomNumber,

      // Optional room location.
      location_id: locationId || null,

      // Initial operational states are required by RoomCreate.
      occupancy_status: occupancyStatus,
      housekeeping_status: housekeepingStatus,
      availability_status: availabilityStatus,

      // Only supply a reason for an out-of-order room.
      out_of_order_reason: requiresReason
        ? reason.trim()
        : null,
    };

    onCreate(payload);
  }

  return (
    <div
      className="rooms-create-modal-backdrop"
      onMouseDown={(event) => {
        if (
          event.target === event.currentTarget &&
          !saving
        ) {
          onClose();
        }
      }}
    >
      <section
        className="rooms-create-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="rooms-create-title"
      >
        {/* HEADER */}

        <header className="rooms-create-header">
          <div>
            <p className="rooms-eyebrow">
              PROPERTY OPERATIONS
            </p>

            <h2 id="rooms-create-title">
              Add a new room
            </h2>

            <p>
              Register a room in your property inventory.
            </p>
          </div>

          <button
            type="button"
            className="rooms-close-button"
            onClick={onClose}
            disabled={saving}
            aria-label="Close create room form"
          >
            ×
          </button>
        </header>

        {/* FORM */}

        <form
          className="rooms-create-form"
          onSubmit={handleSubmit}
        >
          <div className="rooms-create-fields">

            {/* ROOM NUMBER */}

            <div className="rooms-create-field rooms-create-field--full">
              <label htmlFor="create-room-number">
                Room number *
              </label>

              <input
                id="create-room-number"
                type="text"
                value={roomNumber}
                onChange={(event) =>
                  setRoomNumber(event.target.value)
                }
                placeholder="e.g. 101, 205, A-12"
                maxLength={30}
                required
                // autoFocus
                disabled={saving}
              />

              <span className="rooms-create-help">
                Room numbers must be unique within this property.
              </span>
            </div>

            {/* LOCATION */}

            {canViewLocations && (
              <div className="rooms-create-field rooms-create-field--full">
                <label htmlFor="create-room-location">
                  Property location
                </label>

                <select
                  id="create-room-location"
                  value={locationId}
                  onChange={(event) =>
                    setLocationId(event.target.value)
                  }
                  disabled={saving || locationsLoading}
                >
                  <option value="">
                    No location assigned
                  </option>

                  {locations.map((location) => (
                    <option
                      key={location.location_id}
                      value={location.location_id}
                    >
                      {location.name}
                      {" · "}
                      {String(location.location_type)
                        .replace(/_/g, " ")}
                    </option>
                  ))}
                </select>

                <span className="rooms-create-help">
                  Only active property locations are available.
                </span>

                {locationsLoading && (
                  <span className="rooms-create-help">
                    Loading locations...
                  </span>
                )}

                {locationsError && (
                  <div
                    className="rooms-create-location-error"
                    role="alert"
                  >
                    <span>{locationsError}</span>

                    <button
                      type="button"
                      onClick={onRetryLocations}
                      disabled={saving || locationsLoading}
                    >
                      Retry
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* OCCUPANCY */}

            <div className="rooms-create-field">
              <label htmlFor="create-room-occupancy">
                Initial occupancy *
              </label>

              <select
                id="create-room-occupancy"
                value={occupancyStatus}
                onChange={(event) =>
                  setOccupancyStatus(event.target.value)
                }
                required
                disabled={saving}
              >
                <option value="vacant">Vacant</option>
                <option value="reserved">Reserved</option>
                <option value="occupied">Occupied</option>
              </select>
            </div>

            {/* HOUSEKEEPING */}

            <div className="rooms-create-field">
              <label htmlFor="create-room-housekeeping">
                Initial housekeeping *
              </label>

              <select
                id="create-room-housekeeping"
                value={housekeepingStatus}
                onChange={(event) =>
                  setHousekeepingStatus(event.target.value)
                }
                required
                disabled={saving}
              >
                <option value="dirty">Dirty</option>
                <option value="cleaning">Cleaning</option>
                <option value="cleaned">Cleaned</option>
                <option value="inspected">Inspected</option>
                <option value="ready">Ready</option>
              </select>
            </div>

            {/* AVAILABILITY */}

            <div className="rooms-create-field rooms-create-field--full">
              <label htmlFor="create-room-availability">
                Initial availability *
              </label>

              <select
                id="create-room-availability"
                value={availabilityStatus}
                onChange={(event) => {
                  setAvailabilityStatus(event.target.value);
                  setReason("");
                }}
                required
                disabled={saving}
              >
                <option value="available">Available</option>
                <option value="out_of_order">
                  Out of order
                </option>
              </select>
            </div>

            {/* OUT OF ORDER REASON */}

            {requiresReason && (
              <div className="rooms-create-field rooms-create-field--full">
                <label htmlFor="create-room-reason">
                  Out-of-order reason *
                </label>

                <textarea
                  id="create-room-reason"
                  value={reason}
                  onChange={(event) =>
                    setReason(event.target.value)
                  }
                  placeholder="Explain why this room is unavailable..."
                  maxLength={500}
                  rows={3}
                  required
                  disabled={saving}
                />

                <span className="rooms-create-help">
                  Maximum 500 characters.
                </span>
              </div>
            )}

            {/* OPTIONAL ROOM TYPE NOTE */}

            <p className="rooms-create-note">
              Room type classification can be configured when
              the Room Type module is introduced.
            </p>

            {/* SERVER ERROR */}

            {error && (
              <div
                className="rooms-create-error"
                role="alert"
              >
                <span>!</span>
                {error}
              </div>
            )}

          </div>

          {/* FOOTER */}

          <footer className="rooms-create-footer">
            <button
              type="button"
              className="rooms-create-cancel"
              onClick={onClose}
              disabled={saving}
            >
              Cancel
            </button>

            <button
              type="submit"
              className="rooms-create-submit"
              disabled={
                saving ||
                !roomNumber.trim() ||
                (requiresReason && !reason.trim())
              }
            >
              {saving ? "Creating room..." : "Create Room"}
            </button>
          </footer>

        </form>
      </section>
    </div>
  );
}




function RoomDetailsDrawer({
  room,
  onClose,
  canUpdateOccupancy,
  canUpdateHousekeeping,
  canUpdateAvailability,
  onUpdateStatus,
  updatingDimension,
  actionFeedback,
}) {
  if (!room) return null;

  return (
    <div
      className="rooms-drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <aside
        className="rooms-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="rooms-drawer-title"
      >
        {/* DRAWER HEADER */}

        <div className="rooms-drawer-header">
          <div>
            <p className="rooms-eyebrow">ROOM DETAILS</p>

            <h2 id="rooms-drawer-title">
              Room {room.room_number}
            </h2>
          </div>

          <button
            type="button"
            className="rooms-close-button"
            onClick={onClose}
            aria-label="Close room details"
          >
            ×
          </button>
        </div>

        <div className="rooms-drawer-content">

          {/* STATUS MANAGEMENT */}

          <section className="rooms-detail-section">
            <div className="rooms-detail-section-heading">
              <h3>Operational status</h3>

              <span className="rooms-edit-hint">
                Role-based controls
              </span>
            </div>

            <div className="rooms-status-management">

              {/* OCCUPANCY */}

              <RoomStatusEditor
                label="Occupancy"
                value={room.occupancy_status}
                dimension="occupancy"
                canEdit={canUpdateOccupancy}
                busy={Boolean(updatingDimension)}
                saving={updatingDimension === "occupancy"}
                options={[
                  { value: "vacant", label: "Vacant" },
                  { value: "reserved", label: "Reserved" },
                  { value: "occupied", label: "Occupied" },
                ]}
                onSave={(value) =>
                  onUpdateStatus("occupancy", {
                    occupancy_status: value,
                  })
                }
              />

              {/* HOUSEKEEPING */}

              <RoomStatusEditor
                label="Housekeeping"
                value={room.housekeeping_status}
                dimension="housekeeping"
                canEdit={canUpdateHousekeeping}
                busy={Boolean(updatingDimension)}
                saving={updatingDimension === "housekeeping"}
                options={[
                  { value: "dirty", label: "Dirty" },
                  { value: "cleaning", label: "Cleaning" },
                  { value: "cleaned", label: "Cleaned" },
                  { value: "inspected", label: "Inspected" },
                  { value: "ready", label: "Ready" },
                ]}
                onSave={(value) =>
                  onUpdateStatus("housekeeping", {
                    housekeeping_status: value,
                  })
                }
              />

              {/* AVAILABILITY */}

              <RoomAvailabilityEditor
                room={room}
                canEdit={canUpdateAvailability}
                busy={Boolean(updatingDimension)}
                saving={updatingDimension === "availability"}
                onSave={(payload) =>
                  onUpdateStatus("availability", payload)
                }
              />

            </div>
          </section>

          {/* UPDATE FEEDBACK */}

          {actionFeedback && (
            <div
              className={[
                "rooms-action-feedback",
                `rooms-action-feedback--${actionFeedback.type}`,
              ].join(" ")}
              role={
                actionFeedback.type === "error"
                  ? "alert"
                  : "status"
              }
            >
              <span>
                {actionFeedback.type === "success" ? "✓" : "!"}
              </span>

              {actionFeedback.message}
            </div>
          )}

          {/* OUT OF ORDER INFORMATION */}

          {getStatusValue(room.availability_status) ===
            "out_of_order" && (
            <section className="rooms-out-of-order-note">
              <span className="rooms-note-icon">!</span>

              <div>
                <strong>Room is out of order</strong>

                <p>
                  {room.out_of_order_reason ||
                    "No reason has been recorded."}
                </p>
              </div>
            </section>
          )}

          {/* ROOM INFORMATION */}

          <section className="rooms-detail-section">
            <h3>Room information</h3>

            <div className="rooms-detail-row">
              <span>Room number</span>
              <strong>{room.room_number}</strong>
            </div>

            <div className="rooms-detail-row">
              <span>Room ID</span>
              <strong className="rooms-detail-id">
                {room.room_id}
              </strong>
            </div>

            <div className="rooms-detail-row">
              <span>Floor</span>
              <strong>
                {room.floor ?? "Not specified"}
              </strong>
            </div>

            <div className="rooms-detail-row">
              <span>Location ID</span>
              <strong className="rooms-detail-id">
                {room.location_id || "Not assigned"}
              </strong>
            </div>

            <div className="rooms-detail-row">
              <span>Room type ID</span>
              <strong className="rooms-detail-id">
                {room.room_type_id || "Not assigned"}
              </strong>
            </div>
          </section>

          {/* TIMESTAMPS */}

          <section className="rooms-detail-section">
            <h3>Last updated</h3>

            <div className="rooms-detail-row">
              <span>Status updated</span>
              <strong>
                {formatDate(room.status_updated_at)}
              </strong>
            </div>

            <div className="rooms-detail-row">
              <span>Availability updated</span>
              <strong>
                {formatDate(room.availability_updated_at)}
              </strong>
            </div>

            <div className="rooms-detail-row">
              <span>Out of order since</span>
              <strong>
                {formatDate(room.out_of_order_since)}
              </strong>
            </div>
          </section>

          <p className="rooms-readonly-note">
            Changes are recorded against your active workspace
            identity and reflected in the room inventory.
          </p>

        </div>
      </aside>
    </div>
  );
}



export default function RoomsPanel({ association }) {
  const business = association?.business_id;
  const client = association?.client_id;
  // const actorType = association?.actor_type;

  const [rooms, setRooms] = useState([]);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");

  const [occupancyFilter, setOccupancyFilter] = useState("all");
  const [housekeepingFilter, setHousekeepingFilter] = useState("all");
  const [availabilityFilter, setAvailabilityFilter] = useState("all");

  const [selectedRoom, setSelectedRoom] = useState(null);

  const [updatingDimension, setUpdatingDimension] = useState(null);

  const [actionFeedback, setActionFeedback] = useState(null);



  // -----------------------------------------
  // ROOM CREATION STATE
  // -----------------------------------------

  const [isCreateRoomOpen, setIsCreateRoomOpen] =
    useState(false);

  const [creatingRoom, setCreatingRoom] =
    useState(false);

  const [createRoomError, setCreateRoomError] =
    useState(null);

  const [createRoomNotice, setCreateRoomNotice] =
    useState(null);


  // Locations used by the creation form.

  const [locations, setLocations] = useState([]);

  const [locationsLoading, setLocationsLoading] =
    useState(false);

  const [locationsError, setLocationsError] =
    useState(null);


  const canUpdateOccupancy = hasPermission(
    association,
    "room.update_occupancy"
  );

  const canCreateRoom = hasPermission(
    association,
    "room.create"
  );

  const canViewLocations = hasPermission(
    association,
    "location.view"
  );

  

  const canUpdateHousekeeping = hasPermission(
    association,
    "room.update_housekeeping"
  );

  const canUpdateAvailability = hasPermission(
    association,
    "room.update_availability"
  );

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

  // -----------------------------------------
  // FETCH ROOMS
  // -----------------------------------------

  const fetchRooms = useCallback(
    async ({ quiet = false } = {}) => {
      if (!business || !client || !association) {
        setError("Workspace information is missing.");

        if (!quiet) {
          setLoading(false);
        }

        return;
      }

      if (quiet) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      try {
        const response = await fetch(
          `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/rooms`,
          getAuthenticatedOptions()
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data.detail || "Failed to fetch rooms."
          );
        }

        // The backend returns a direct list of RoomRecord objects.
        if (!Array.isArray(data)) {
          throw new Error("Invalid rooms response.");
        }

        setRooms(data);
        setError(null);

        // Keep the selected drawer synchronized with fresh data.
        setSelectedRoom((current) => {
          if (!current) return null;

          return (
            data.find(
              (room) => room.room_id === current.room_id
            ) ?? null
          );
        });
      } catch (err) {
        console.error("Failed to fetch rooms:", err);

        setError(
          err.message || "Unable to load room information."
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [business, client, association, getAuthenticatedOptions]
  );

  

  // -----------------------------------------
  // FETCH ACTIVE LOCATIONS FOR ROOM CREATION
  // -----------------------------------------

  const fetchLocationsForCreate = useCallback(
    async () => {
      if (!business || !client) {
        setLocationsError(
          "Workspace information is missing."
        );
        return;
      }

      try {
        setLocationsLoading(true);
        setLocationsError(null);

        const response = await fetch(
          `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/locations`,
          getAuthenticatedOptions()
        );

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            getResponseError(
              data,
              "Failed to load property locations."
            )
          );
        }

        if (
          data.success !== true ||
          !Array.isArray(data.locations)
        ) {
          throw new Error(
            "The server returned an invalid location response."
          );
        }

        // Inactive locations cannot be assigned to new rooms.
        setLocations(
          data.locations.filter(
            (location) => location.is_active
          )
        );

      } catch (err) {
        console.error(
          "Failed to load locations for room creation:",
          err
        );

        setLocationsError(
          err.message || "Unable to load property locations."
        );

      } finally {
        setLocationsLoading(false);
      }
    },
    [
      business,
      client,
      getAuthenticatedOptions,
    ]
  );



  useEffect(() => {
    if (
      isCreateRoomOpen &&
      canViewLocations
    ) {
      fetchLocationsForCreate();
    }
  }, [
    isCreateRoomOpen,
    canViewLocations,
    fetchLocationsForCreate,
  ]);




  // -----------------------------------------
  // CREATE ROOM
  // -----------------------------------------

  const createRoom = async (payload) => {
    if (creatingRoom) return;

    if (!canCreateRoom) {
      setCreateRoomError(
        "Your current workspace cannot create rooms."
      );
      return;
    }

    if (!business || !client || !association) {
      setCreateRoomError(
        "Workspace information is missing."
      );
      return;
    }

    try {
      setCreatingRoom(true);
      setCreateRoomError(null);
      setCreateRoomNotice(null);

      const response = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/rooms`,
        getAuthenticatedOptions("POST", payload)
      );

      const createdRoom = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          getResponseError(
            createdRoom,
            "Unable to create the room."
          )
        );
      }

      // The endpoint returns RoomRecord directly.
      // Validate the response before changing local state.
      if (
        !createdRoom ||
        !createdRoom.room_id ||
        createdRoom.room_number !== payload.room_number ||
        createdRoom.business_id !== business ||
        createdRoom.client_id !== client
      ) {
        throw new Error(
          "The server returned an invalid room creation response."
        );
      }

      // Immediately update the room inventory.
      setRooms((currentRooms) => [
        ...currentRooms.filter(
          (room) => room.room_id !== createdRoom.room_id
        ),
        createdRoom,
      ]);

      // Close the form.
      setIsCreateRoomOpen(false);
      setCreateRoomError(null);

      // Display success feedback on the Rooms page.
      setCreateRoomNotice({
        type: "success",
        message: `Room ${createdRoom.room_number} was created successfully.`,
      });

    } catch (err) {
      console.error("Room creation failed:", err);

      setCreateRoomError(
        err.message || "Unable to create the room."
      );

    } finally {
      setCreatingRoom(false);
    }
  };




  // -----------------------------------------
  // UPDATE ROOM STATUS
  // -----------------------------------------

  const updateRoomStatus = async (dimension, payload) => {
    if (!selectedRoom || updatingDimension) return;

    const roomId = selectedRoom.room_id;

    const dimensionLabels = {
      occupancy: "Occupancy",
      housekeeping: "Housekeeping",
      availability: "Availability",
    };

    try {
      setActionFeedback(null);
      setError(null);
      setUpdatingDimension(dimension);

      const response = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/rooms/${encodeURIComponent(roomId)}/${dimension}`,
        getAuthenticatedOptions("PATCH", payload)
      );

      const updatedRoom = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          updatedRoom?.detail ||
          `Failed to update ${dimensionLabels[dimension].toLowerCase()} status.`
        );
      }

      // The backend returns the updated RoomRecord directly.
      if (
        !updatedRoom ||
        updatedRoom.room_id !== roomId
      ) {
        throw new Error(
          "The server returned an invalid room response."
        );
      }

      // Update the room inventory immediately.
      // Summary statistics and filters are derived from this state.
      setRooms((currentRooms) =>
        currentRooms.map((room) =>
          room.room_id === roomId
            ? updatedRoom
            : room
        )
      );

      // Keep the open drawer synchronized.
      setSelectedRoom((currentRoom) =>
        currentRoom?.room_id === roomId
          ? updatedRoom
          : currentRoom
      );

      setActionFeedback({
        type: "success",
        message: `${dimensionLabels[dimension]} status updated successfully.`,
      });

    } catch (err) {
      console.error("Room status update failed:", err);

      setActionFeedback({
        type: "error",
        message:
          err.message ||
          "Unable to update room status.",
      });

    } finally {
      setUpdatingDimension(null);
    }
  };


  // -----------------------------------------
  // INITIAL LOAD + AUTOMATIC REFRESH
  // -----------------------------------------

  useEffect(() => {
    fetchRooms();

    const interval = setInterval(() => {
      fetchRooms({ quiet: true });
    }, 45000);

    return () => clearInterval(interval);
  }, [fetchRooms]);

  // -----------------------------------------
  // CLOSE DRAWER WITH ESCAPE
  // -----------------------------------------

  useEffect(() => {
    if (!selectedRoom) return;

    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setSelectedRoom(null);
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [selectedRoom]);

  // -----------------------------------------
  // ROOM STATISTICS
  // -----------------------------------------

  const statistics = useMemo(() => {
    return {
      total: rooms.length,

      occupied: rooms.filter(
        (room) =>
          getStatusValue(room.occupancy_status) === "occupied"
      ).length,

      vacant: rooms.filter(
        (room) =>
          getStatusValue(room.occupancy_status) === "vacant"
      ).length,

      housekeeping: rooms.filter((room) =>
        ["dirty", "cleaning"].includes(
          getStatusValue(room.housekeeping_status)
        )
      ).length,

      outOfOrder: rooms.filter(
        (room) =>
          getStatusValue(room.availability_status) === "out_of_order"
      ).length,
    };
  }, [rooms]);

  // -----------------------------------------
  // SEARCH + FILTER
  // -----------------------------------------

  const filteredRooms = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();

    return rooms
      .filter((room) => {
        const matchesSearch =
          !query ||
          String(room.room_number ?? "").toLowerCase().includes(query) ||
          String(room.room_id ?? "").toLowerCase().includes(query) ||
          String(room.floor ?? "").toLowerCase().includes(query);

        const matchesOccupancy =
          occupancyFilter === "all" ||
          getStatusValue(room.occupancy_status) === occupancyFilter;

        const matchesHousekeeping =
          housekeepingFilter === "all" ||
          getStatusValue(room.housekeeping_status) === housekeepingFilter;

        const matchesAvailability =
          availabilityFilter === "all" ||
          getStatusValue(room.availability_status) === availabilityFilter;

        return (
          matchesSearch &&
          matchesOccupancy &&
          matchesHousekeeping &&
          matchesAvailability
        );
      })
      .sort((a, b) =>
        String(a.room_number ?? "").localeCompare(
          String(b.room_number ?? ""),
          undefined,
          { numeric: true }
        )
      );
  }, [
    rooms,
    searchQuery,
    occupancyFilter,
    housekeepingFilter,
    availabilityFilter,
  ]);

  const clearFilters = () => {
    setSearchQuery("");
    setOccupancyFilter("all");
    setHousekeepingFilter("all");
    setAvailabilityFilter("all");
  };

  const hasActiveFilters =
    searchQuery.trim() !== "" ||
    occupancyFilter !== "all" ||
    housekeepingFilter !== "all" ||
    availabilityFilter !== "all";

  // -----------------------------------------
  // RENDER
  // -----------------------------------------

  return (
    <div className="rooms-page">

      {/* PAGE HEADER */}

      <header className="rooms-page-header">
        <div>
          <p className="rooms-eyebrow">
            PROPERTY OPERATIONS
          </p>

          <h1>Rooms</h1>

          <p className="rooms-page-description">
            Monitor occupancy, housekeeping and room availability
            across your property.
          </p>
        </div>

        <div className="rooms-page-actions">

          {canCreateRoom && (
            <button
              type="button"
              className="rooms-create-button"
              onClick={() => {
                setCreateRoomError(null);
                setCreateRoomNotice(null);
                setIsCreateRoomOpen(true);
              }}
              disabled={creatingRoom}
            >
              <span aria-hidden="true">+</span>
              Add Room
            </button>
          )}

          <button
            type="button"
            className="rooms-refresh-button"
            onClick={() => fetchRooms()}
            disabled={loading || refreshing}
          >
            <span className={refreshing ? "rooms-spin" : ""}>
              ↻
            </span>

            {refreshing ? "Refreshing..." : "Refresh"}
          </button>

        </div>
      </header>

      {/* ERROR BANNER */}

      {error && (
        <div className="rooms-error-banner" role="alert">
          <span>!</span>

          <div>
            <strong>Unable to update room information</strong>
            <p>{error}</p>
          </div>

          <button
            type="button"
            onClick={() => fetchRooms()}
          >
            Try again
          </button>
        </div>
      )}


      {createRoomNotice && (
        <div
          className={[
            "rooms-action-feedback",
            `rooms-action-feedback--${createRoomNotice.type}`,
          ].join(" ")}
          role="status"
        >
          <span>✓</span>
          {createRoomNotice.message}
        </div>
      )}

      {/* SUMMARY CARDS */}

      <section className="rooms-stats-grid">
        <div className="rooms-stat-card rooms-stat-card--total">
          <span className="rooms-stat-icon">▦</span>
          <p>Total rooms</p>
          <strong>{loading ? "—" : statistics.total}</strong>
          <span>Registered rooms</span>
        </div>

        <div className="rooms-stat-card rooms-stat-card--occupied">
          <span className="rooms-stat-icon">◉</span>
          <p>Occupied</p>
          <strong>{loading ? "—" : statistics.occupied}</strong>
          <span>Currently occupied</span>
        </div>

        <div className="rooms-stat-card rooms-stat-card--vacant">
          <span className="rooms-stat-icon">◇</span>
          <p>Vacant</p>
          <strong>{loading ? "—" : statistics.vacant}</strong>
          <span>Currently vacant</span>
        </div>

        <div className="rooms-stat-card rooms-stat-card--attention">
          <span className="rooms-stat-icon">✦</span>
          <p>Housekeeping</p>
          <strong>{loading ? "—" : statistics.housekeeping}</strong>
          <span>Dirty or being cleaned</span>
        </div>

        <div className="rooms-stat-card rooms-stat-card--out">
          <span className="rooms-stat-icon">!</span>
          <p>Out of order</p>
          <strong>{loading ? "—" : statistics.outOfOrder}</strong>
          <span>Unavailable rooms</span>
        </div>
      </section>

      {/* FILTER TOOLBAR */}

      <section className="rooms-toolbar">
        <div className="rooms-search">
          <span aria-hidden="true">⌕</span>

          <input
            type="search"
            placeholder="Search room number..."
            value={searchQuery}
            onChange={(event) =>
              setSearchQuery(event.target.value)
            }
            aria-label="Search rooms"
          />
        </div>

        <select
          value={occupancyFilter}
          onChange={(event) =>
            setOccupancyFilter(event.target.value)
          }
          aria-label="Filter by occupancy"
        >
          <option value="all">All occupancy</option>
          <option value="vacant">Vacant</option>
          <option value="reserved">Reserved</option>
          <option value="occupied">Occupied</option>
        </select>

        <select
          value={housekeepingFilter}
          onChange={(event) =>
            setHousekeepingFilter(event.target.value)
          }
          aria-label="Filter by housekeeping"
        >
          <option value="all">All housekeeping</option>
          <option value="dirty">Dirty</option>
          <option value="cleaning">Cleaning</option>
          <option value="cleaned">Cleaned</option>
          <option value="inspected">Inspected</option>
          <option value="ready">Ready</option>
        </select>

        <select
          value={availabilityFilter}
          onChange={(event) =>
            setAvailabilityFilter(event.target.value)
          }
          aria-label="Filter by availability"
        >
          <option value="all">All availability</option>
          <option value="available">Available</option>
          <option value="out_of_order">Out of order</option>
        </select>

        {hasActiveFilters && (
          <button
            type="button"
            className="rooms-clear-button"
            onClick={clearFilters}
          >
            Clear filters
          </button>
        )}
      </section>

      {/* ROOM GRID HEADER */}

      <div className="rooms-grid-heading">
        <div>
          <h2>Room inventory</h2>
          <p>
            {loading
              ? "Loading rooms..."
              : `${filteredRooms.length} of ${rooms.length} rooms`}
          </p>
        </div>

        <span className="rooms-grid-hint">
          Select a room to view details
        </span>
      </div>

      {/* LOADING STATE */}

      {loading && rooms.length === 0 && (
        <div className="rooms-loading-grid">
          {Array.from({ length: 6 }).map((_, index) => (
            <div
              className="rooms-card-skeleton"
              key={index}
            />
          ))}
        </div>
      )}

      {/* EMPTY STATE */}

      {!loading && rooms.length === 0 && !error && (
        <div className="rooms-empty-state">
          <span className="rooms-empty-icon">▦</span>
          <h3>No rooms registered yet</h3>
          <p>
            Rooms created for this property will appear here.
          </p>
        </div>
      )}

      {/* FILTERED EMPTY STATE */}

      {!loading && rooms.length > 0 && filteredRooms.length === 0 && (
        <div className="rooms-empty-state">
          <span className="rooms-empty-icon">⌕</span>
          <h3>No matching rooms</h3>
          <p>
            Try changing your search or clearing the filters.
          </p>

          <button
            type="button"
            onClick={clearFilters}
          >
            Clear filters
          </button>
        </div>
      )}

      {/* ROOM CARDS */}

      {filteredRooms.length > 0 && (
        <section className="rooms-card-grid">
          {filteredRooms.map((room) => (
            <button
              type="button"
              key={room.room_id}
              className={[
                "rooms-card",
                getStatusValue(room.availability_status) === "out_of_order"
                  ? "rooms-card--unavailable"
                  : "",
              ].join(" ")}
              onClick={() => {setActionFeedback(null);
                setSelectedRoom(room)
              }}
              aria-label={`View details for room ${room.room_number}`}
            >
              <div className="rooms-card-top">
                <div className="rooms-card-symbol">
                  <span>⌂</span>
                </div>

                <span className="rooms-card-number">
                  ROOM {room.room_number}
                </span>

                <span className="rooms-card-arrow">↗</span>
              </div>

              <div className="rooms-card-main">
                <h3>{room.room_number}</h3>

                <p>
                  {room.floor != null
                    ? `Floor ${room.floor}`
                    : "Room overview"}
                </p>
              </div>

              <div className="rooms-card-statuses">
                <StatusBadge
                  label="Occupancy"
                  value={room.occupancy_status}
                  dimension="occupancy"
                />

                <StatusBadge
                  label="Housekeeping"
                  value={room.housekeeping_status}
                  dimension="housekeeping"
                />

                <StatusBadge
                  label="Availability"
                  value={room.availability_status}
                  dimension="availability"
                />
              </div>

              <div className="rooms-card-footer">
                <span>
                  {getStatusValue(room.availability_status) === "out_of_order"
                    ? "Unavailable"
                    : "View room details"}
                </span>

                <span>→</span>
              </div>
            </button>
          ))}
        </section>
      )}



      {/* CREATE ROOM DIALOG */}

        {isCreateRoomOpen && (
          <RoomCreateDialog
            locations={locations}
            locationsLoading={locationsLoading}
            locationsError={locationsError}
            canViewLocations={canViewLocations}
            onRetryLocations={fetchLocationsForCreate}
            onClose={() => {
              if (creatingRoom) return;

              setIsCreateRoomOpen(false);
              setCreateRoomError(null);
            }}
            onCreate={createRoom}
            saving={creatingRoom}
            error={createRoomError}
          />
        )}

      {/* ROOM DETAILS DRAWER */}

      <RoomDetailsDrawer
        room={selectedRoom}
        onClose={() => {
          setSelectedRoom(null);
          setActionFeedback(null);
        }}
        canUpdateOccupancy={canUpdateOccupancy}
        canUpdateHousekeeping={canUpdateHousekeeping}
        canUpdateAvailability={canUpdateAvailability}
        onUpdateStatus={updateRoomStatus}
        updatingDimension={updatingDimension}
        actionFeedback={actionFeedback}
      />

    </div>
  );
}
