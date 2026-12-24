// src/services/authService.js

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "https://llm-rag-document-qa-3.onrender.com"
).replace(/\/+$/, "");

export class AuthServiceError extends Error {
  constructor(message, status = 0, details = null) {
    super(message);
    this.name = "AuthServiceError";
    this.status = status;
    this.details = details;
  }
}

async function request(path, options = {}) {
  const headers = {
    Accept: "application/json",
    ...(options.body ? { "Content-Type": "application/json" } : {}),
    ...options.headers,
  };

  let response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
      credentials: "include",
    });
  } catch (error) {
    throw new AuthServiceError(
      "Unable to connect to the server. Please check your connection.",
      0,
      error
    );
  }

  const responseText = await response.text();
  let data = null;

  if (responseText) {
    try {
      data = JSON.parse(responseText);
    } catch {
      data = responseText;
    }
  }

  if (!response.ok) {
    const message =
      typeof data?.detail === "string"
        ? data.detail
        : typeof data === "string" && data
          ? data
          : `Request failed with status ${response.status}.`;

    throw new AuthServiceError(message, response.status, data);
  }

  return data;
}

async function login({ email, password }) {
  return request("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

async function getCurrentUserAssociations() {
  return request("/auth/me/associations", {
    method: "GET",
  });
}

async function logout() {
  return request("/auth/logout", {
    method: "POST",
  });
}

async function logoutAll() {
  return request("/auth/logout-all", {
    method: "POST",
  });
}

const authService = {
  login,
  getCurrentUserAssociations,
  logout,
  logoutAll,
};

export default authService;
