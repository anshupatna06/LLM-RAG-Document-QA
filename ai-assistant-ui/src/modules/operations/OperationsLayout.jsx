
import { useEffect, useState } from "react";


import OperationsSidebar from "./OperationsSidebar";
import OperationsHeader from "./OperationsHeader";
import WorkspaceRouter from "./WorkspaceRouter";

import {
  getNavigationItems,
  getWorkspaceProfile,
} from "./accessControl";

export default function OperationsLayout({
  user,
  association,
  onLogout,
  onSwitchAssociation,
}) {
  const navigationItems = getNavigationItems(association);
  const workspaceProfile = getWorkspaceProfile(association);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // -----------------------------------------
  // DEFAULT WORKSPACE SECTION
  // -----------------------------------------

  // Overview is the landing page for both Manager
  // and Staff workspaces, provided it is implemented.
  const defaultSection =
    navigationItems.find(
      (item) =>
        item.id === "overview" &&
        item.implemented
    )?.id ??
    navigationItems.find(
      (item) => item.implemented
    )?.id ??
    null;

  const [requestedSection, setRequestedSection] =
    useState(defaultSection);

  // -----------------------------------------
  // RESET SECTION WHEN ACTOR CHANGES
  // -----------------------------------------

  useEffect(() => {
    setRequestedSection(defaultSection);
  }, [
    association?.actor_type,
    association?.staff_id,
    association?.tenant_membership_id,
    association?.role,
    association?.business_id,
    association?.client_id,
    defaultSection,
  ]);

  // -----------------------------------------
  // VALIDATE SELECTED SECTION
  // -----------------------------------------

  const selectedItem = navigationItems.find(
    (item) => item.id === requestedSection
  );

  const activeSection = selectedItem?.implemented
    ? requestedSection
    : defaultSection;

  // -----------------------------------------
  // RENDER WORKSPACE
  // -----------------------------------------

  return (
    <div
      className={`ops-shell ${
        sidebarCollapsed ? "is-sidebar-collapsed" : ""
      }`}
    >

      <OperationsSidebar
        activeSection={activeSection}
        navigationItems={navigationItems}
        onNavigate={setRequestedSection}
        isCollapsed={sidebarCollapsed}
        onToggleCollapse={() =>
          setSidebarCollapsed((previous) => !previous)
        }
      />

      <div className="ops-main-column">

        <OperationsHeader
          user={user}
          association={association}
          workspaceProfile={workspaceProfile}
          onLogout={onLogout}
          onSwitchAssociation={onSwitchAssociation}
        />

        <main className="ops-main-content">
          <WorkspaceRouter
            activeSection={activeSection}
            association={association}
          />
        </main>

      </div>

    </div>
  );
}
