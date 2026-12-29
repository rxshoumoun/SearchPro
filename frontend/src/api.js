const API_BASE = import.meta.env.VITE_API_BASE || "";

export function reportClientLog(level, message, context) {
  try {
    fetch(`${API_BASE}/api/logs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ level, message, context }),
      keepalive: true,
    }).catch(() => {});
  } catch {
    // Logging must never break the UI.
  }
}

async function parseError(response) {
  let detail = `Request failed (${response.status})`;
  try {
    const data = await response.json();
    if (data?.detail) {
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    }
  } catch {
    // Keep the generic message when the body is not JSON.
  }
  const error = new Error(detail);
  error.status = response.status;
  return error;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
  } catch (networkError) {
    reportClientLog("error", "network_error", { path, error: String(networkError) });
    throw new Error("Cannot reach the SearchPro server. Is it running?");
  }
  if (!response.ok) {
    const error = await parseError(response);
    if (response.status >= 500) {
      reportClientLog("error", "server_error", { path, status: response.status, error: error.message });
    }
    throw error;
  }
  return response.json();
}

export const api = {
  health: () => request("/api/health"),
  listChats: () => request("/api/chats"),
  getChat: (chatId) => request(`/api/chats/${chatId}`),
  startResearch: (payload) =>
    request("/api/research", { method: "POST", body: JSON.stringify(payload) }),
  startPlan: (chatId, payload) =>
    request(`/api/chats/${chatId}/plan`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getJob: (jobId) => request(`/api/jobs/${jobId}`),
  cancelJob: (jobId) => request(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
  renameChat: (chatId, topic) =>
    request(`/api/chats/${chatId}`, {
      method: "PATCH",
      body: JSON.stringify({ topic }),
    }),
  deleteChat: (chatId) => request(`/api/chats/${chatId}`, { method: "DELETE" }),
  exportUrl: (chatId, format, upTo) =>
    `${API_BASE}/api/chats/${chatId}/export?format=${format}` +
    (upTo ? `&up_to=${upTo}` : ""),
  uploadPdfs: async (files, chatId) => {
    const formData = new FormData();
    for (const file of files) formData.append("files", file);
    if (chatId !== null && chatId !== undefined) {
      formData.append("chat_id", String(chatId));
    }
    let response;
    try {
      response = await fetch(`${API_BASE}/api/uploads`, {
        method: "POST",
        body: formData,
      });
    } catch (networkError) {
      reportClientLog("error", "pdf_network_error", { error: String(networkError) });
      throw new Error("Cannot reach the SearchPro server. Is it running?");
    }
    if (!response.ok) {
      throw await parseError(response);
    }
    return response.json();
  },
  listUploads: (chatId) =>
    request(
      chatId === null || chatId === undefined
        ? "/api/uploads"
        : `/api/uploads?chat_id=${chatId}`,
    ),
  deleteUpload: (uploadId) =>
    request(`/api/uploads/${uploadId}`, { method: "DELETE" }),
};
