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
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // -----------------------------------------
  // DEFAULT WORKSPACE SECTION
  // -----------------------------------------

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
  // RESET WHEN ACTOR CHANGES
  // -----------------------------------------

  useEffect(() => {
    setRequestedSection(defaultSection);
    setMobileMenuOpen(false);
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
  // NAVIGATION
  // -----------------------------------------

  function handleNavigate(sectionId) {
    setRequestedSection(sectionId);
    setMobileMenuOpen(false);
  }

  function handleToggleMobileMenu() {
    // Ensure the mobile drawer always displays
    // its complete navigation labels.
    setSidebarCollapsed(false);

    setMobileMenuOpen((previous) => !previous);
  }

  // Close the drawer using the Escape key.
  useEffect(() => {
    if (!mobileMenuOpen) return;

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        setMobileMenuOpen(false);
      }
    }

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [mobileMenuOpen]);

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
        onNavigate={handleNavigate}
        isCollapsed={sidebarCollapsed}
        isMobileOpen={mobileMenuOpen}
        onToggleCollapse={() =>
          setSidebarCollapsed((previous) => !previous)
        }
      />

      {/* Mobile navigation backdrop */}
      {mobileMenuOpen && (
        <button
          type="button"
          className="ops-mobile-backdrop"
          aria-label="Close navigation menu"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <div className="ops-main-column">

        <OperationsHeader
          user={user}
          association={association}
          workspaceProfile={workspaceProfile}
          onLogout={onLogout}
          onSwitchAssociation={onSwitchAssociation}
          mobileMenuOpen={mobileMenuOpen}
          onToggleMobileMenu={handleToggleMobileMenu}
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
