
import { useState } from "react";

const HOTEL_NAME = (
  import.meta.env.VITE_HOTEL_NAME || "Your Hotel"
).trim();


// --------------------------------------------------
// Initial session bootstrap
// --------------------------------------------------

export function AuthLoadingScreen() {
  return (
    <main className="auth-page">
      <section className="auth-card">
        <div className="auth-spinner" />
        <h2>Checking your session</h2>
        <p>Please wait while we verify your account.</p>
      </section>
    </main>
  );
}


// --------------------------------------------------
// Login screen
// --------------------------------------------------

export function LoginScreen({ onLogin, error }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();

    setIsSubmitting(true);

    try {
      await onLogin({
        email: email.trim(),
        password,
      });
    } catch {
      // AuthProvider stores the error in authentication state.
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <main className="auth-page auth-page-login">
      <section className="auth-login-shell">

        {/* ---------------------------------------
            LEFT: HOTEL BRANDING
        --------------------------------------- */}

        <div className="auth-brand-panel">

          <div className="auth-brand-top">
            <div className="auth-brand-mark">H</div>

            <div className="auth-brand-identity">
              <strong>{HOTEL_NAME}</strong>
              <span>HOTEL OPERATIONS</span>
            </div>
          </div>


          <div className="auth-brand-copy">

            <span className="auth-brand-eyebrow">
              DAILY OPERATIONS MANAGEMENT SYSTEM
            </span>

            <h1>
              Welcome to
              <span>{HOTEL_NAME}</span>
            </h1>

            <h2>
              Let's keep every room and every team
              ready to serve.
            </h2>

            <p className="auth-brand-description">
              Bring your hotel's daily operations into{" "}
              <strong>one connected workspace.</strong>

              <span>
                Track room availability, service requests,
                staff responsibilities, tasks and schedules
                — all from one place.
              </span>
            </p>

          </div>


          <div className="auth-feature-list">

            <div className="auth-feature">
              <span className="auth-feature-dot" />
              <span>Room &amp; availability management</span>
            </div>

            <div className="auth-feature">
              <span className="auth-feature-dot" />
              <span>Service request tracking</span>
            </div>

            <div className="auth-feature">
              <span className="auth-feature-dot" />
              <span>Staff &amp; task coordination</span>
            </div>

            <div className="auth-feature">
              <span className="auth-feature-dot" />
              <span>Schedules &amp; daily operations</span>
            </div>

          </div>


          <div className="auth-brand-footer">
            <span>ONE HOTEL.</span>
            <strong>ONE CONNECTED WORKSPACE.</strong>
          </div>

        </div>


        {/* ---------------------------------------
            RIGHT: LOGIN FORM
        --------------------------------------- */}

        <div className="auth-login-panel">

          <div className="auth-login-heading">

            <span className="auth-login-eyebrow">
              SECURE WORKSPACE ACCESS
            </span>

            <h2>Welcome back</h2>

            <p>
              Sign in to continue to {HOTEL_NAME}'s
              operations workspace.
            </p>

          </div>


          <form
            onSubmit={handleSubmit}
            className="auth-form auth-login-form"
          >

            <label htmlFor="login-email">
              Email address
            </label>

            <input
              id="login-email"
              type="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="Enter your email address"
              autoComplete="username"
              required
            />


            <label htmlFor="login-password">
              Password
            </label>

            <input
              id="login-password"
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Enter your password"
              autoComplete="current-password"
              required
            />


            {error && (
              <p className="auth-error" role="alert">
                {error}
              </p>
            )}


            <button
              type="submit"
              className="auth-primary-button"
              disabled={isSubmitting}
            >
              {isSubmitting ? "Signing in..." : "Sign in to workspace"}
            </button>

          </form>


          <div className="auth-login-footer">
            <span className="auth-security-dot" />
            Authorized hotel personnel only
          </div>

        </div>

      </section>

      <p className="auth-page-footer">
        {HOTEL_NAME} · Daily Operations Management
      </p>

    </main>
  );
}


// --------------------------------------------------
// No active Staff or TenantMembership
// --------------------------------------------------

export function NoAssociationScreen({ user, onLogout }) {
  async function handleLogout() {
    try {
      await onLogout();
    } catch {
      // Local authentication state is cleared by AuthProvider.
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-card">
        <span className="auth-eyebrow">ACCOUNT VERIFIED</span>

        <h1>No workspace available</h1>

        <p>
          You are signed in, but your account does not currently have
          an active staff or tenant membership association.
        </p>

        {user?.email && (
          <p className="auth-user-email">{user.email}</p>
        )}

        <p className="auth-secondary-text">
          Contact your tenant administrator to get access to a workspace.
        </p>

        <button
          className="auth-secondary-button"
          onClick={handleLogout}
        >
          Sign out
        </button>
      </section>
    </main>
  );
}



function formatAssociationRole(role) {
  if (!role) return "Workspace";

  return String(role)
    .replace(/[_-]/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}


function getAssociationDescription(association) {
  const descriptions = {
    manager:
      "Oversee hotel operations, rooms, teams and schedules.",

    receptionist:
      "Manage front-office activity and guest service requests.",

    housekeeping_supervisor:
      "Coordinate housekeeping teams, assignments and room readiness.",

    housekeeping_attendant:
      "View assigned work and update housekeeping tasks.",
  };

  return (
    descriptions[String(association.role).toLowerCase()] ||
    "Access the operational tools assigned to your workspace."
  );
}




// --------------------------------------------------
// Multiple available associations
// --------------------------------------------------


export function AssociationSelector({
  associations,
  onSelect,
  onLogout,
}) {
  const [selectionError, setSelectionError] = useState(null);

  function handleSelect(association) {
    try {
      setSelectionError(null);
      onSelect(association);
    } catch (error) {
      setSelectionError(error.message);
    }
  }

  async function handleLogout() {
    try {
      await onLogout();
    } catch {
      // Local authentication state is cleared by AuthProvider.
    }
  }

  return (
    <main className="auth-page auth-page-selector">

      <section className="auth-selector-shell">

        {/* Hotel identity */}

        <header className="auth-selector-brand">

          <div className="auth-brand-mark">H</div>

          <div className="auth-brand-identity">
            <strong>{HOTEL_NAME}</strong>
            <span>HOTEL OPERATIONS</span>
          </div>

        </header>


        {/* Workspace heading */}

        <div className="auth-selector-heading">

          <span className="auth-login-eyebrow">
            YOUR WORKSPACE
          </span>

          <h1>Where would you like to begin?</h1>

          <p>
            Choose your role to access the tools and
            responsibilities assigned to your workspace.
          </p>

        </div>


        {/* Association cards */}

        <div className="auth-association-list">

          {associations.map((association) => {
            const isStaff = association.actor_type === "staff";

            const role = formatAssociationRole(
              association.role
            );

            const roleKey = String(
              association.role
            ).toLowerCase();

            const icon = {
              manager: "M",
              receptionist: "R",
              housekeeping_supervisor: "S",
              housekeeping_attendant: "A",
            }[roleKey] || (isStaff ? "S" : "M");

            return (
              <button
                key={[
                  association.actor_type,
                  association.actor_id,
                  association.business_id,
                  association.client_id,
                ].join(":")}
                type="button"
                className="auth-association-option"
                onClick={() => handleSelect(association)}
                aria-label={`Enter ${role} workspace`}
              >

                <span className="auth-association-icon">
                  {icon}
                </span>


                <span className="auth-association-content">

                  <span className="auth-association-title">
                    {role}
                  </span>

                  <span className="auth-association-description">
                    {getAssociationDescription(association)}
                  </span>

                  <span className="auth-association-meta">
                    {HOTEL_NAME} · {isStaff ? "Staff Workspace" : "Management Workspace"}
                  </span>

                </span>


                <span className="auth-association-action">
                  <span>Enter workspace</span>
                  <span aria-hidden="true">→</span>
                </span>

              </button>
            );
          })}

        </div>


        {selectionError && (
          <p className="auth-error" role="alert">
            {selectionError}
          </p>
        )}


        {/* Footer */}

        <footer className="auth-selector-footer">

          <button
            type="button"
            className="auth-selector-signout"
            onClick={handleLogout}
          >
            Sign out
          </button>

          <span>
            ONE HOTEL. ONE CONNECTED WORKSPACE.
          </span>

        </footer>

      </section>

    </main>
  );
}


// --------------------------------------------------
// Session bootstrap failed
// --------------------------------------------------

export function AuthErrorScreen({ message, onRetry, onLogout }) {
  const [isRetrying, setIsRetrying] = useState(false);

  async function handleRetry() {
    setIsRetrying(true);

    try {
      await onRetry();
    } catch {
      // AuthProvider retains the error state.
    } finally {
      setIsRetrying(false);
    }
  }

  async function handleLogout() {
    try {
      await onLogout();
    } catch {
      // Local authentication state is cleared by AuthProvider.
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-card">
        <h1>Unable to load your workspace</h1>

        <p className="auth-error" role="alert">
          {message || "Something went wrong while checking your session."}
        </p>

        <button
          className="auth-primary-button"
          onClick={handleRetry}
          disabled={isRetrying}
        >
          {isRetrying ? "Retrying..." : "Try again"}
        </button>

        <button
          className="auth-secondary-button"
          onClick={handleLogout}
        >
          Sign out
        </button>
      </section>
    </main>
  );
}
