
export default function OperationsSidebar({
  activeSection,
  navigationItems,
  onNavigate,
  isCollapsed = false,
  onToggleCollapse,
  isMobileOpen = false,
}) {
  const workspaceItems = navigationItems.filter(
    (item) => item.section === "workspace"
  );

  const administrationItems = navigationItems.filter(
    (item) => item.section === "administration"
  );

  function renderItem(item) {
    return (
      <button
        key={item.id}
        type="button"
        className={`ops-nav-item ${
          activeSection === item.id ? "is-active" : ""
        } ${
          !item.implemented ? "ops-nav-disabled" : ""
        }`}
        aria-current={
          activeSection === item.id ? "page" : undefined
        }
        disabled={!item.implemented}
        title={
          item.implemented
            ? item.label
            : "This module has not been implemented yet."
        }
        onClick={() => {
          if (item.implemented) {
            onNavigate(item.id);
          }
        }}
      >
        <span className="ops-nav-icon">
          {item.short}
        </span>

        {!isCollapsed && (
          <span className="ops-nav-label">
            {item.label}
          </span>
        )}

        {!item.implemented && !isCollapsed && (
          <span className="ops-nav-soon">
            Soon
          </span>
        )}
      </button>
    );
  }

  return (
    <aside
      id="ops-navigation-drawer"
      aria-label="Operations navigation"
      className={`ops-sidebar ${
        isCollapsed ? "is-collapsed" : ""
      } ${
        isMobileOpen ? "is-mobile-open" : ""
      }`}
    >
      <div className="ops-sidebar-brand">
        <div className="ops-brand-icon">H</div>

        {!isCollapsed && (
          <div className="ops-brand-text">
            <strong>HOTEL OPS</strong>
            <span>OPERATIONS CONSOLE</span>
          </div>
        )}

        <button
          type="button"
          className="ops-sidebar-toggle"
          onClick={onToggleCollapse}
          aria-label={
            isCollapsed ? "Expand sidebar" : "Collapse sidebar"
          }
          aria-expanded={!isCollapsed}
          title={
            isCollapsed ? "Expand sidebar" : "Collapse sidebar"
          }
        >
          <span aria-hidden="true">
            {isCollapsed ? "›" : "‹"}
          </span>
        </button>
      </div>

      <div className="ops-sidebar-divider" />

      <nav className="ops-navigation">

        {!isCollapsed && (
          <p className="ops-nav-heading">
            WORKSPACE
          </p>
        )}

        {workspaceItems.map(renderItem)}

        {administrationItems.length > 0 && (
          <>
            {!isCollapsed && (
              <p className="ops-nav-heading ops-planned-heading">
                ADMINISTRATION
              </p>
            )}

            {administrationItems.map(renderItem)}
          </>
        )}

      </nav>

      <div
        className="ops-sidebar-footer"
        title="Operations workspace"
      >
        <span className="ops-footer-dot" />

        {!isCollapsed && "Operations workspace"}
      </div>

    </aside>
  );
}
