// Every call to the API goes through here, so the URL and error handling live in one place.

// Vite replaces import.meta.env.VITE_* at build time, from web/.env or the environment.
const API_URL = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '')

export class ApiError extends Error {
  constructor(message, status, requestId = null) {
    super(message)
    this.status = status
    this.requestId = requestId // the log entry for a failed /ask, if there is one
  }
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...options.headers },
    })
  } catch {
    // fetch only throws when there's no response at all: API down, wrong URL, or CORS.
    throw new ApiError(`Can't reach the API at ${API_URL}. Is it running?`, 0)
  }

  const body = await response.json().catch(() => null)
  if (!response.ok) {
    // Our errors look like {detail: "text"} or {detail: {message, request_id}};
    // FastAPI's validation errors (422) are {detail: [ ... ]}.
    const detail = body?.detail
    const message =
      typeof detail === 'string'
        ? detail
        : (detail?.message ?? `Request failed (${response.status})`)
    throw new ApiError(message, response.status, detail?.request_id ?? null)
  }
  return body
}

export function ask(question) {
  return request('/ask', { method: 'POST', body: JSON.stringify({ question }) })
}

export function listLogs({ limit = 50, offset = 0, refused, failed } = {}) {
  const params = new URLSearchParams({ limit, offset })
  if (refused !== undefined) params.set('refused', refused)
  if (failed !== undefined) params.set('failed', failed)
  return request(`/logs?${params}`)
}

export function getLog(id) {
  return request(`/logs/${id}`)
}
