// import { useEffect, useState } from "react"

// export default function RequestsPanel({business = "hotel", client}) {

//   const [requests, setRequests] = useState([])

//   const [filter, setFilter] = useState("all")

//   const [loading, setLoading] = useState(true)
//   const [error, setError] = useState(null)
//   const hotelName = client || "Taj"

//   /* -----------------------------------
//       FETCH REQUESTS
//   ----------------------------------- */

//   const fetchRequests = async () => {

//     try {
//       setError(null)

//       const res = await fetch(
//         `http://localhost:8000/${business}/${client}/requests`
//       )

//       if (!res.ok) {
//         throw new Error("Failed to fetch requests")
//       }

//       const data = await res.json()

//       console.log(
//         "REQUEST DATA:",
//         data
//       )

//       setRequests(data)

//     } catch (err) {

//       setError(
//         "Unable to connect to the service request system."
//       )
//     }finally{
//       setLoading(false)
//     }
//   }

//   /* -----------------------------------
//       INITIAL LOAD + AUTO REFRESH
//   ----------------------------------- */

//   useEffect(() => {

//     fetchRequests()

//     const interval = setInterval(() => {

//       fetchRequests()

//     }, 50000)

//     return () => clearInterval(interval)

//   }, [])

//   /* -----------------------------------
//       COMPLETE REQUEST
//   ----------------------------------- */

//   const updateRequestStatus = async (requestId, status) => {

//     try {

//       const res = await fetch(
//         `http://localhost:8000/${business}/${client}/request-status`,
//         {

//           method: "PATCH",

//           headers: {
//             "Content-Type": "application/json"
//           },

//           body: JSON.stringify({

//             request_id: requestId,

//             status: status

//           })

//         }
//       )

//       const data = await res.json()


//       if (!res.ok || !data.success) {

//         throw new Error(
//           "Failed to update request"
//         )

//       }

//       fetchRequests()

//     } catch (err) {

//       console.error(
//         "Failed to complete request:",
//         err
//       )

//     }

//   }

//   /* -----------------------------------
//       STATS
//   ----------------------------------- */

//   const pendingCount =
//     requests.filter(
//       r => r.status === "pending"
//     ).length

//   const completedCount =
//     requests.filter(
//       r => r.status === "completed"
//     ).length

//   /* -----------------------------------
//       FILTER LOGIC
//   ----------------------------------- */

//   const filteredRequests =
//     requests.filter(req => {

//       if (filter === "all")
//         return true

//       return req.status === filter
//     })

//     const getStatusLabel = (status) =>{
//       const labels = {
//         pending : "Pending",
//         in_progress: "In Progress",
//         completed: "Completed"
//       }

//       return labels[status] || status
//     }

//   // const audio =
//   //   new Audio("/notification.mp3")

//   // audio.play()




//   /* -----------------------------------
//       UI
//   ----------------------------------- */

//   return (

//     <div className="requests-page">

      

//       {/* HEADER */}
//       {/* LEFT SIDE */}

//       <div className="requests-header">

//         <div className="requests-title">
//           <p className="dashboard-label">
//             OPERATIONS DASHBOARD
//           </p>

//           <h1>Service Requests</h1>

//           <p>
//             Track and manage live guest requests
//           </p>
//         </div>


//         {/* HOTEL BRANDING */}
//         {/* RIGHT SIDE */}

//         <div className="header-actions">


//           <div className="hotel-brand">

//             <div className="hotel-brand-icon">
//               {hotelName.charAt(0).toUpperCase()}
//             </div>

//             <div className="hotel-brand-content">

//               <span className="hotel-brand-name">
//                 {hotelName.toUpperCase()}
//               </span>

//               <span className="hotel-brand-subtitle">
//                 Guest Service Operations
//               </span>

//             </div>

//           </div>

//           {/* LIVE STATUS */}
//           <div className="live-indicator">
//             <span className="live-dot"></span>
//               Live Updates
//           </div>
        

//         </div>

//       </div>  

//       {/* STATS */}

//       <div className="stats-grid">

//         <div className="stats-card">

//           <h2>{pendingCount}</h2>

//           <p>Pending Requests</p>

//         </div>

//         <div className="stats-card">

//           <h2>{completedCount}</h2>

//           <p>Completed Today</p>

//         </div>

//         <div className="stats-card">

//           <h2>{requests.length}</h2>

//           <p>Total Requests</p>

//         </div>

//       </div>

//       {/* FILTERS */}

//       <div className="filter-row">

//         <button
//           className={
//             filter === "all"
//             ? "active-filter"
//             : ""
//           }
//           onClick={() => setFilter("all")}
//         >
//           All
//         </button>

//         <button
//           className={
//             filter === "pending"
//             ? "active-filter"
//             : ""
//           }
//           onClick={() => setFilter("pending")}
//         >
//           Pending
//         </button>

//         <button
//           className={
//             filter === "completed"
//             ? "active-filter"
//             : ""
//           }
//           onClick={() => setFilter("completed")}
//         >
//           Completed
//         </button>

//       </div>

//       {/* REQUESTS */}

//       <div className="requests-grid">

//         {filteredRequests.map((req) => (

//           <div
//             key={req.request_id}
//             className="request-card"
//           >

//             {/* TOP */}

//             <div className="request-top">

//               <span className="request-id">
//                 {req.request_id}
//               </span>

//               <span
//                 className={`status ${req.status}`}
//               >

//                 {req.status === "in_progress" && (
//                   <span className="status-dot"></span>
//                 )}
                
//                 {getStatusLabel(req.status)}
//               </span>

//             </div>

            

//             <p className="request-label">
//               GUEST REQUEST
//             </p>

//             <h2 className="request-title">
//               {req.display_text}
//             </h2>

//             <div className="request-room">
//               🛏️ Room {req.room}
//             </div>

//             <p className="request-time">
//               🕒 Received at {req.time}
//             </p>

//             {/* BUTTON */}

//             < div className = "request-action">

//               {req.status === "pending" && (

//                 <button
//                   className="start-btn"
//                   onClick={() =>
//                     updateRequestStatus(
//                       req.request_id,
//                       "in_progress"
//                     )
//                   }
//                 > 
//                   Start Service
//                 </button>

//               )}



//               {req.status === "in_progress" && (

//                 <button
//                   className="complete-btn"
//                   onClick={() =>
//                     updateRequestStatus(
//                       req.request_id,
//                       "completed"
//                     )
//                   }
//                 >
//                   Mark Complete
//                 </button>

//               )}


//               {req.status === "completed" && (
 
//                 <div className="completed-state">

//                   <span className="completed-check">
//                     ✓
//                   </span>

//                     Service Completed

//                 </div>

//               )}

//               </div>
//             </div>

//           ))}

//       </div>

//       {loading && (
//         <div className="dashboard-state">
//           Loading service requests...
//         </div>
//       )}

//       {error && (
//         <div className="dashboard-error">
//         {error}
//         </div>
//       )}

//     </div>
//   )
// }






import { useCallback, useEffect, useState } from "react";
import { hasPermission } from "../../modules/operations/accessControl";
import ServiceRequestCard from "./ServiceRequestCard";
import { getActorHeaders } from "../../utils/actorHeaders";

const API_BASE_URL = "https://llm-rag-document-qa-3.onrender.com";

export default function RequestsPanel({
  business,
  client,
  association,
}) {
  const [requests, setRequests] = useState([]);
  const [filter, setFilter] = useState("all");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [updatingRequestId, setUpdatingRequestId] = useState(null);

  const hotelName = client || "Taj";



  const getAuthenticatedOptions = (method = "GET") => {
    return {
      method,
      credentials: "include",
      headers: getActorHeaders(association),
    };
  };

  /*
   * GET ALL SERVICE REQUESTS
   *
   * Protected endpoint:
   * GET /{business_id}/{client_id}/service-requests
   */
  const fetchRequests = useCallback(async () => {
    if (!business || !client || !association) {
      setError("Workspace information is missing.");
      setLoading(false);
      return;
    }

    try {
      setError(null);

      const res = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/service-requests`,
        // {
        //   method: "GET",
        //   credentials: "include",
        // }
        getAuthenticatedOptions("GET")
      );

      const data = await res.json();

      if (!res.ok) {
        throw new Error(
          data.detail || "Failed to fetch service requests."
        );
      }

      if (!Array.isArray(data.requests)) {
        throw new Error("Invalid service request response.");
      }

      setRequests(data.requests);
    } catch (err) {
      console.error("Failed to fetch service requests:", err);

      setError(
        err.message ||
          "Unable to connect to the service request system."
      );
    } finally {
      setLoading(false);
    }
  }, [business, client, association?.actor_type]);

  /*
   * INITIAL LOAD + AUTO REFRESH
   */
  useEffect(() => {
    fetchRequests();

    const interval = setInterval(() => {
      fetchRequests();
    }, 50000);

    return () => clearInterval(interval);
  }, [fetchRequests]);



  /*
 * FETCH ACTIVITY HISTORY FOR ONE SERVICE REQUEST
 */
  const fetchRequestActivity = useCallback(
    async (requestId) => {
      const response = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/service-requests/${encodeURIComponent(requestId)}/activity`,
        {
          method: "GET",
          credentials: "include",
          headers: getActorHeaders(association),
        }
      );

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to fetch request activity."
        );
      }

      if (!Array.isArray(data.activities)) {
        throw new Error("Invalid activity-history response.");
      }

      return data.activities;
    },
    [
      business,
      client,
      association?.actor_type,
      association?.actor_id,
      association?.staff_id,
    ]
  );
  /*
   * SERVICE REQUEST LIFECYCLE ACTIONS
   *
   * All actions use POST endpoints.
   */
  const performRequestAction = async (requestId, action) => {
    if (updatingRequestId) return;

    try {
      setError(null);
      setUpdatingRequestId(requestId);

      const res = await fetch(
        `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/service-requests/${requestId}/${action}`,
        // {
        //   method: "POST",
        //   credentials: "include",
        // }
        getAuthenticatedOptions("POST")
      );

      const data = await res.json();

      if (!res.ok || !data.success) {
        throw new Error(
          data.detail || "Unable to update the service request."
        );
      }

      // Reload the authoritative list returned by the backend.
      await fetchRequests();
    } catch (err) {
      console.error("Service request action failed:", err);
      setError(err.message);
    } finally {
      setUpdatingRequestId(null);
    }
  };

  /*
   * PERMISSION CHECKS
   *
   * These checks control button visibility only.
   * The backend remains responsible for authorization.
   */
  const canStartRequest = hasPermission(
    association,
    "service_request.update"
  );

  const canSubmitForVerification = hasPermission(
    association,
    "service_request.submit_for_verification"
  );

  const canVerifyRequest = hasPermission(
    association,
    "service_request.verify"
  );

  /*
   * STATS
   */
  const pendingCount = requests.filter(
    (r) => r.status === "pending"
  ).length;

  const completedCount = requests.filter(
    (r) => r.status === "completed"
  ).length;

  /*
   * FILTER LOGIC
   */
  const filteredRequests = requests.filter((req) => {
    if (filter === "all") return true;
    return req.status === filter;
  });

  /*
   * STATUS LABELS
   */
  const getStatusLabel = (status) => {
    const labels = {
      pending: "Pending",
      in_progress: "In Progress",
      awaiting_verification: "Awaiting Verification",
      completed: "Completed",
      cancelled: "Cancelled",
    };

    return labels[status] || status;
  };

  /*
   * UI
   */
  return (
    <div className="requests-page">

      {/* HEADER */}
      <div className="requests-header">

        <div className="requests-title">
          <p className="dashboard-label">
            OPERATIONS DASHBOARD
          </p>

          <h1>Service Requests</h1>

          <p>
            Track and manage live guest requests
          </p>
        </div>

        {/* HOTEL BRANDING */}
        <div className="header-actions">

          <div className="hotel-brand">

            <div className="hotel-brand-icon">
              {hotelName.charAt(0).toUpperCase()}
            </div>

            <div className="hotel-brand-content">

              <span className="hotel-brand-name">
                {hotelName.toUpperCase()}
              </span>

              <span className="hotel-brand-subtitle">
                Guest Service Operations
              </span>

            </div>
          </div>

          {/* LIVE STATUS */}
          <div className="live-indicator">
            <span className="live-dot"></span>
            Live Updates
          </div>

        </div>
      </div>

      {/* STATS */}
      <div className="stats-grid">

        <div className="stats-card">
          <h2>{pendingCount}</h2>
          <p>Pending Requests</p>
        </div>

        <div className="stats-card">
          <h2>{completedCount}</h2>
          <p>Completed Requests</p>
        </div>

        <div className="stats-card">
          <h2>{requests.length}</h2>
          <p>Total Requests</p>
        </div>

      </div>

      {/* FILTERS */}
      <div className="filter-row">

        {[
          { value: "all", label: "All" },
          { value: "pending", label: "Pending" },
          { value: "in_progress", label: "In Progress" },
          {
            value: "awaiting_verification",
            label: "Awaiting Verification",
          },
          { value: "completed", label: "Completed" },
          { value: "cancelled", label: "Cancelled" },
        ].map((item) => (
          <button
            key={item.value}
            className={
              filter === item.value ? "active-filter" : ""
            }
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
          Loading service requests...
        </div>
      )}

      {/* REQUESTS */}
      {/* REQUESTS */}
      {!loading && !error && (
        <div className="requests-grid">

          {filteredRequests.map((req) => (
            <ServiceRequestCard
              key={req.request_id}
              request={req}
              getStatusLabel={getStatusLabel}
              canStartRequest={canStartRequest}
              canSubmitForVerification={canSubmitForVerification}
              canVerifyRequest={canVerifyRequest}
              updatingRequestId={updatingRequestId}
              onAction={performRequestAction}
              onLoadActivity={fetchRequestActivity}
            />
          ))}

          {filteredRequests.length === 0 && (
            <div className="dashboard-state">
              No service requests found for this filter.
            </div>
          )}

        </div>
      )}

    </div>
  );
}
