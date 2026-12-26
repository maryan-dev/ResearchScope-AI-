const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request(path, options = {}) {
  let res;
  try {
    // JSON bodies get a JSON header; FormData sets its own multipart header.
    const headers = typeof options.body === "string" ? { "Content-Type": "application/json" } : {};
    res = await fetch(`${API_URL}${path}`, { headers, ...options });
  } catch {
    throw new Error(`Cannot reach the API at ${API_URL}. Is the backend running?`);
  }

  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const message = Array.isArray(detail)
      ? detail.map((d) => d.msg.replace(/^Value error, /, "")).join(" ")
      : detail || `Request failed (${res.status})`;
    throw new Error(message);
  }
  return body;
}

export const predictPaper = (title, abstract) =>
  request("/predict", { method: "POST", body: JSON.stringify({ title, abstract }) });

export const extractFromFile = (file) => {
  const form = new FormData();
  form.append("file", file);
  return request("/extract", { method: "POST", body: form });
};

