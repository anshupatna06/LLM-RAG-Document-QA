const HOTEL_NAME = (
  import.meta.env.VITE_HOTEL_NAME || "Your Hotel"
).trim();

function formatLabel(value) {
  if (!value) return "";

  return String(value)
    .replace(/[_-]/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export default function OperationsHeader({
  user,
  association,
  workspaceProfile,
  onSwitchAssociation,
  onLogout,
  mobileMenuOpen = false,
  onToggleMobileMenu,
}) {
  const actorLabel = formatLabel(association.actor_type);

  const roleLabel = formatLabel(
    association.role ??
    association.staff_role ??
    association.tenant_membership_role
  );

  const identityLabel = [
    actorLabel,
    roleLabel,
  ].filter(Boolean).join(" · ");

  return (
    <header className="ops-header">

      {/* Mobile navigation button */}
      <button
        type="button"
        className="ops-mobile-menu-button"
        onClick={onToggleMobileMenu}
        aria-label={
          mobileMenuOpen
            ? "Close navigation menu"
            : "Open navigation menu"
        }
        aria-expanded={mobileMenuOpen}
        aria-controls="ops-navigation-drawer"
      >
        <span aria-hidden="true">
          {mobileMenuOpen ? "×" : "☰"}
        </span>
      </button>

      <div className="ops-header-context">

        <span className="ops-header-eyebrow">
          {workspaceProfile.title.toUpperCase()}
        </span>

        <strong>{HOTEL_NAME}</strong>

      </div>

      <div className="ops-header-actions">

        <div className="ops-user-context">

          <span className="ops-user-email">
            {user?.email}
          </span>

          <span className="ops-user-role">
            {identityLabel}
          </span>

        </div>

        <button
          type="button"
          className="ops-switch-button"
          onClick={onSwitchAssociation}
        >
          Switch workspace
        </button>

        <button
          type="button"
          className="ops-logout-button"
          onClick={onLogout}
        >
          Sign out
        </button>

      </div>

    </header>
  );
}
