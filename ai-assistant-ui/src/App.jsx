// // import ChatWindow from "./components/chat/ChatWindow"
// // import Sidebar from "./components/Sidebars/Sidebar"

// // function App() {

// //   return (

// //     <div className="app-layout">
      
// //       <h1>Hotel AI Assistant</h1>

// //       <Sidebar/>

// //       <ChatWindow/>

// //     </div>

// //   )
// // }

// // export default App

// // import ChatWindow from "./components/chat/ChatWindow"
// // import RequestsPanel from "./components/hotel/RequestsPanel"
// // import HotelLayout from "./modules/hotel/HotelLayout"
// // // import ExplorePanel from "./components/hotel/ExplorePanel"
// // // import BranchesPanel from "./components/hotel/BranchesPanel"
// // import Sidebar from "./components/Sidebars/Sidebar"
// // import { useState } from "react"
// // import { useParams } from "react-router-dom"
// // import { useLocation } from "react-router-dom"
// // import { useEffect } from "react"

// // function App() {

// //   const params = useParams()
// //   const location = useLocation()

// //   const [business, setBusiness] = useState("hotel")
// //   const [client, setClient] = useState("taj")
// //   const business = params.business || "hotel"
// //   const client = params.client || "taj"
// //   const [adminSidebarOpen, setAdminSidebarOpen] = useState(true)
// //   const [explorePanelOpen, setExplorePanelOpen] = useState(true)


// //   return (

// //   <>
  
// //     {location.pathname.startsWith("/admin") ? (

// //       <RequestsPanel
// //         business={business}
// //         client={client}
// //       />

// //     ) : (

// //       <div className="app-layout">

// //         {/* SIDEBAR */}
// //         {!(params.business && params.client) && (
// //           <Sidebar
// //             business={business}
// //             setBusiness={setBusiness}
// //             client={client}
// //             setClient={setClient}
// //             sidebarOpen={adminSidebarOpen}
// //           />
// //         )}

// //         {/* BUSINESS LAYOUT */}
// //         {business === "hotel" && (
// //           <HotelLayout
// //             business={business}
// //             client={client}
// //             adminSidebarOpen={adminSidebarOpen}
// //             setAdminSidebarOpen={setAdminSidebarOpen}

// //             explorePanelOpen={explorePanelOpen}
// //             setExplorePanelOpen={setExplorePanelOpen}
// //           />
// //         )}

// //       </div>

// //     )}

// //   </>
// //   )
// // }
// // // export default App


// import RequestsPanel from "./components/hotel/RequestsPanel"
// import HotelLayout from "./modules/hotel/HotelLayout"
// import Sidebar from "./components/Sidebars/Sidebar"

// import { useState } from "react"
// import { useParams, useLocation } from "react-router-dom"

// function App() {

//   const params = useParams()
//   const location = useLocation()

//   const business = params.business || "hotel"
//   const client = params.client || "taj"

//   const [adminSidebarOpen, setAdminSidebarOpen] = useState(true)
//   const [explorePanelOpen, setExplorePanelOpen] = useState(true)

//   const isAdminRoute = location.pathname.startsWith("/admin")

//   return (
//     <>
//       {isAdminRoute ? (

//         <RequestsPanel
//           business={business}
//           client={client}
//         />

//       ) : (

//         <div className="app-layout">

//           {/* SIDEBAR */}
//           {!(params.business && params.client) && (
//             <Sidebar
//               business={business}
//               client={client}
//               sidebarOpen={adminSidebarOpen}
//             />
//           )}

//           {/* BUSINESS LAYOUT */}
//           {business === "hotel" && (
//             <HotelLayout
//               business={business}
//               client={client}
//               adminSidebarOpen={adminSidebarOpen}
//               setAdminSidebarOpen={setAdminSidebarOpen}
//               explorePanelOpen={explorePanelOpen}
//               setExplorePanelOpen={setExplorePanelOpen}
//             />
//           )}

//         </div>
//       )}
//     </>
//   )
// }

// export default App




// import { useState } from "react";
// import { useParams, useLocation } from "react-router-dom";

// import RequestsPanel from "./components/hotel/RequestsPanel";
// import HotelLayout from "./modules/hotel/HotelLayout";
// import Sidebar from "./components/Sidebars/Sidebar";

// import { useAuth } from "./context/AuthProvider";

// import {
//   AuthLoadingScreen,
//   LoginScreen,
//   NoAssociationScreen,
//   AssociationSelector,
//   AuthErrorScreen,
// } from "./modules/auth/AuthViews";


// function App() {
//   const params = useParams();
//   const location = useLocation();

//   const {
//     status,
//     user,
//     associations,
//     activeAssociation,
//     error,
//     login,
//     logout,
//     refreshSession,
//     selectAssociation,
//   } = useAuth();

//   const business = params.business || "hotel";
//   const client = params.client || "taj";

//   const [adminSidebarOpen, setAdminSidebarOpen] = useState(true);
//   const [explorePanelOpen, setExplorePanelOpen] = useState(true);

//   const isAdminRoute = location.pathname.startsWith("/admin");


//   // -----------------------------------------
//   // Protected admin / request-management route
//   // -----------------------------------------

//   if (isAdminRoute) {
//     if (status === "loading") {
//       return <AuthLoadingScreen />;
//     }

//     if (status === "unauthenticated") {
//       return (
//         <LoginScreen
//           onLogin={login}
//           error={error}
//         />
//       );
//     }

//     if (status === "error") {
//       return (
//         <AuthErrorScreen
//           message={error}
//           onRetry={refreshSession}
//           onLogout={logout}
//         />
//       );
//     }

//     if (associations.length === 0) {
//       return (
//         <NoAssociationScreen
//           user={user}
//           onLogout={logout}
//         />
//       );
//     }

//     if (!activeAssociation) {
//       return (
//         <AssociationSelector
//           associations={associations}
//           onSelect={selectAssociation}
//           onLogout={logout}
//         />
//       );
//     }

//     // Tenant context comes from the selected backend association,
//     // never directly from URL parameters.
//     return (
//       <RequestsPanel
//         business={activeAssociation.business_id}
//         client={activeAssociation.client_id}
//       />
//     );
//   }


//   // -----------------------------------------
//   // Existing hotel assistant - unchanged
//   // -----------------------------------------

//   return (
//     <div className="app-layout">

//       {!(params.business && params.client) && (
//         <Sidebar
//           business={business}
//           client={client}
//           sidebarOpen={adminSidebarOpen}
//         />
//       )}

//       {business === "hotel" && (
//         <HotelLayout
//           business={business}
//           client={client}
//           adminSidebarOpen={adminSidebarOpen}
//           setAdminSidebarOpen={setAdminSidebarOpen}
//           explorePanelOpen={explorePanelOpen}
//           setExplorePanelOpen={setExplorePanelOpen}
//         />
//       )}

//     </div>
//   );
// }

// export default App;


import { useState } from "react";
import { useParams, useLocation } from "react-router-dom";

import HotelLayout from "./modules/hotel/HotelLayout";
import Sidebar from "./components/Sidebars/Sidebar";

import { useAuth } from "./context/AuthProvider";

import OperationsLayout from "./modules/operations/OperationsLayout";

import {
  AuthLoadingScreen,
  LoginScreen,
  NoAssociationScreen,
  AssociationSelector,
  AuthErrorScreen,
} from "./modules/auth/AuthViews";

function App() {
  const params = useParams();
  const location = useLocation();

  const {
    status,
    user,
    associations,
    activeAssociation,
    error,
    login,
    logout,
    refreshSession,
    selectAssociation,
    clearAssociationSelection,
  } = useAuth();

  const business = params.business || "hotel";
  const client = params.client || "taj";

  const [adminSidebarOpen, setAdminSidebarOpen] = useState(true);
  const [explorePanelOpen, setExplorePanelOpen] = useState(true);

  const isAdminRoute = location.pathname.startsWith("/admin");

  // -----------------------------------------
  // AUTHENTICATED OPERATIONS WORKSPACE
  // -----------------------------------------

  if (isAdminRoute) {

    if (status === "loading") {
      return <AuthLoadingScreen />;
    }

    if (status === "unauthenticated") {
      return (
        <LoginScreen
          onLogin={login}
          error={error}
        />
      );
    }

    if (status === "error") {
      return (
        <AuthErrorScreen
          message={error}
          onRetry={refreshSession}
          onLogout={logout}
        />
      );
    }

    if (associations.length === 0) {
      return (
        <NoAssociationScreen
          user={user}
          onLogout={logout}
        />
      );
    }

    if (!activeAssociation) {
      return (
        <AssociationSelector
          associations={associations}
          onSelect={selectAssociation}
          onLogout={logout}
        />
      );
    }

    return (
      <OperationsLayout
        user={user}
        association={activeAssociation}
        onLogout={logout}
        onSwitchAssociation={clearAssociationSelection}
      />
    );
  }

  // -----------------------------------------
  // EXISTING HOTEL ASSISTANT
  // -----------------------------------------

  return (
    <div className="app-layout">

      {!(params.business && params.client) && (
        <Sidebar
          business={business}
          client={client}
          sidebarOpen={adminSidebarOpen}
        />
      )}

      {business === "hotel" && (
        <HotelLayout
          business={business}
          client={client}
          adminSidebarOpen={adminSidebarOpen}
          setAdminSidebarOpen={setAdminSidebarOpen}
          explorePanelOpen={explorePanelOpen}
          setExplorePanelOpen={setExplorePanelOpen}
        />
      )}

    </div>
  );
}

export default App;