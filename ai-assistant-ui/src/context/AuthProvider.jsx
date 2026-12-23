// src/context/AuthProvider.jsx

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import authService from "../services/authService";

const AuthContext = createContext(null);

const unauthenticatedState = {
  status: "unauthenticated",
  user: null,
  associations: [],
  activeAssociation: null,
  error: null,
};

const initialState = {
  ...unauthenticatedState,
  status: "loading",
};

function isSameAssociation(first, second) {
  if (!first || !second) return false;

  return (
    first.actor_type === second.actor_type &&
    first.actor_id === second.actor_id &&
    first.business_id === second.business_id &&
    first.client_id === second.client_id
  );
}

export function AuthProvider({ children }) {
  const [authState, setAuthState] = useState(initialState);

  /*
   * Store the bootstrap response in context.
   *
   * Preserve the active association when it still exists.
   * Automatically select only when exactly one association exists.
   */
  const applyBootstrap = useCallback((data, email = null) => {
    if (
      !data ||
      typeof data.user_id !== "string" ||
      !Array.isArray(data.associations)
    ) {
      throw new Error("The server returned an invalid session response.");
    }

    const associations = data.associations.map((association) => {
      if (!association || association.actor_type !== "staff") {
        return association;
      }

      return {
        ...association,
        staff_id: association.staff_id ?? association.actor_id,
      };
    });

    const invalidAssociation = associations.some((association) => {
      if (
        !association ||
        typeof association.actor_type !== "string" ||
        typeof association.actor_id !== "string" ||
        typeof association.business_id !== "string" ||
        typeof association.client_id !== "string" ||
        typeof association.role !== "string" ||
        !Array.isArray(association.permissions) ||
        association.permissions.some(
          (permission) => typeof permission !== "string"
        )
      ) {
        return true;
      }

      // Every Staff association must have a valid selected Staff ID.
      if (
        association.actor_type === "staff" &&
        (
          typeof association.staff_id !== "string" ||
          !association.staff_id.trim() ||
          association.staff_id !== association.actor_id
        )
      ) {
        return true;
      }

      return false;
    });

    if (invalidAssociation) {
      throw new Error(
        "The server returned an invalid association or permission response."
      );
    }

    setAuthState((previous) => {
      const preservedAssociation = associations.find((association) =>
        isSameAssociation(previous.activeAssociation, association)
      );

      const activeAssociation =
        preservedAssociation ??
        (data.associations.length === 1 ? data.associations[0] : null);

      return {
        status: "authenticated",
        user: {
          user_id: data.user_id,
          email: email ?? previous.user?.email ?? null,
        },
        associations,
        activeAssociation,
        error: null,
      };
    });
  }, []);

  /*
   * Check whether the browser already has a valid session cookie.
   * This runs when the application first loads.
   */
  const refreshSession = useCallback(async () => {
    try {
      const data = await authService.getCurrentUserAssociations();

      applyBootstrap(data);

      return data;
    } catch (error) {
      if (error.status === 401) {
        setAuthState(unauthenticatedState);
      } else {
        setAuthState((previous) => ({
          ...previous,
          status: "error",
          error: error.message,
        }));
      }

      throw error;
    }
  }, [applyBootstrap]);

  useEffect(() => {
    refreshSession().catch(() => {
      // The state already contains the relevant error or auth status.
    });
  }, [refreshSession]);

  /*
   * Login first creates the backend session.
   * Then we bootstrap the user's tenant associations using its cookie.
   */
  const login = useCallback(
    async (credentials) => {
      setAuthState((previous) => ({
        ...previous,
        error: null,
      }));

      let loginResponse = null;

      try {
        loginResponse = await authService.login(credentials);

        const associationResponse =
          await authService.getCurrentUserAssociations();

        if (associationResponse.user_id !== loginResponse.user_id) {
          throw new Error(
            "The login and session responses refer to different users."
          );
        }

        applyBootstrap(associationResponse, loginResponse.email);

        return loginResponse;
      }catch (error) {
        if (loginResponse) {
          // Login succeeded, but association loading failed.
          // The user may already have a valid backend session.
          setAuthState({
            status: "error",
            user: {
              user_id: loginResponse.user_id,
              email: loginResponse.email,
            },
            associations: [],
            activeAssociation: null,
            error: error.message,
          });
        } else {
          // Login itself failed. Keep the login screen visible.
          setAuthState({
            ...unauthenticatedState,
            error: error.message || "Unable to sign in.",
          });
        }

        throw error;
      }
    },
    [applyBootstrap]
  );

  /*
   * Logout locally even if the network request fails.
   * The backend remains responsible for revoking the session.
   */
  const performLogout = useCallback(async (logoutRequest) => {
    let requestError = null;

    try {
      await logoutRequest();
    } catch (error) {
      requestError = error;
    } finally {
      setAuthState(unauthenticatedState);
    }

    if (requestError) {
      throw requestError;
    }
  }, []);

  const logout = useCallback(
    () => performLogout(authService.logout),
    [performLogout]
  );

  const logoutAll = useCallback(
    () => performLogout(authService.logoutAll),
    [performLogout]
  );

  /*
   * Select an association that was actually returned by the backend.
   * This is UI context only, not an authorization decision.
   */
  const selectAssociation = useCallback(
    (requestedAssociation) => {
      const selectedAssociation = authState.associations.find(
        (association) =>
          isSameAssociation(association, requestedAssociation)
      );

      if (!selectedAssociation) {
        throw new Error("This tenant association is not available.");
      }

      setAuthState((previous) => ({
        ...previous,
        activeAssociation: selectedAssociation,
        error: null,
      }));

      return selectedAssociation;
    },
    [authState.associations]
  );


  const clearAssociationSelection = useCallback(() => {
    setAuthState((previous) => {
      if (previous.status !== "authenticated") {
        return previous;
      }

      return {
        ...previous,
        activeAssociation: null,
        error: null,
      };
    });
  }, []);

  const value = useMemo(
    () => ({
      ...authState,
      isAuthenticated: authState.status === "authenticated",
      isLoading: authState.status === "loading",
      login,
      logout,
      logoutAll,
      refreshSession,
      selectAssociation,
      clearAssociationSelection,
    }),
    [
      authState,
      login,
      logout,
      logoutAll,
      refreshSession,
      selectAssociation,
      clearAssociationSelection,
    ]
  );

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);

  if (!context) {
    throw new Error("useAuth must be used inside an AuthProvider.");
  }

  return context;
}