export class ApiError extends Error {
  constructor(detail, status = 500, isAborted = false) {
    super(detail || `Request failed (${status})`);
    this.name = "ApiError";
    this.detail = detail || `Request failed (${status})`;
    this.status = status;
    this.isAborted = Boolean(isAborted);
  }
}

function _extractBlob(entry) {
  if (!entry) return null;
  if (entry instanceof Blob) return entry;
  if (entry.blob instanceof Blob) return entry.blob;
  if (entry.file instanceof Blob) return entry.file;
  return null;
}

function _formatDetail(payload, fallback) {
  if (!payload) return fallback;
  if (typeof payload.detail === "string" && payload.detail.trim()) {
    return payload.detail.trim();
  }
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    return payload.detail
      .map((item) => item?.msg || JSON.stringify(item))
      .join("; ");
  }
  if (typeof payload.message === "string" && payload.message.trim()) {
    return payload.message.trim();
  }
  return fallback;
}

async function _parseErrorResponse(res, fallback) {
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  return new ApiError(_formatDetail(payload, fallback || `HTTP ${res.status}`), res.status);
}

function _wrapAbort(err) {
  if (err instanceof ApiError) return err;
  if (err && err.name === "AbortError") {
    return new ApiError("Request cancelled", 0, true);
  }
  return new ApiError(err?.message || "Network request failed", 0, false);
}

export async function fetchHealth(signal) {
  try {
    const res = await fetch("/api/health", { method: "GET", signal });
    if (!res.ok) {
      throw await _parseErrorResponse(res, "Health check failed");
    }
    return await res.json();
  } catch (err) {
    throw _wrapAbort(err);
  }
}

export async function checkQuality(blob, stage = "front", mirrored = true, signal) {
  const fd = new FormData();
  const fileBlob = _extractBlob(blob);
  if (!fileBlob) {
    throw new ApiError("Missing image frame for quality check", 400);
  }
  fd.append("file", fileBlob, "frame.jpg");
  fd.append("stage", stage);
  fd.append("mirrored", mirrored ? "true" : "false");

  try {
    const res = await fetch("/api/quality-check", {
      method: "POST",
      body: fd,
      signal,
    });
    if (!res.ok) {
      throw await _parseErrorResponse(res, "Quality check failed");
    }
    return await res.json();
  } catch (err) {
    throw _wrapAbort(err);
  }
}

export async function analyzeSingle(blobOrEntry, prefs = {}, signal) {
  const fd = new FormData();
  const fileBlob = _extractBlob(blobOrEntry);
  if (!fileBlob) {
    throw new ApiError("Missing photo for analysis", 400);
  }
  fd.append("file", fileBlob, "capture.jpg");
  fd.append("skin_type", prefs.skin_type ?? "all");
  fd.append("budget_tier", prefs.budget_tier ?? "all");
  fd.append("safety_mode", prefs.safety_mode ?? "standard");

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      body: fd,
      signal,
    });
    if (!res.ok) {
      throw await _parseErrorResponse(res, "Single-view analysis failed");
    }
    return await res.json();
  } catch (err) {
    throw _wrapAbort(err);
  }
}

export async function analyzeMultiview(captures, prefs = {}, signal) {
  const fd = new FormData();
  for (const view of ["front", "left", "right"]) {
    const blob = _extractBlob(captures?.[view]);
    if (!blob) {
      throw new ApiError(`Missing ${view} capture`, 422);
    }
    fd.append(view, blob, `${view}.jpg`);
  }
  fd.append("skin_type", prefs.skin_type ?? "all");
  fd.append("budget_tier", prefs.budget_tier ?? "all");
  fd.append("safety_mode", prefs.safety_mode ?? "standard");

  try {
    const res = await fetch("/api/analyze-multiview", {
      method: "POST",
      body: fd,
      signal,
    });
    if (!res.ok) {
      throw await _parseErrorResponse(res, "Multi-view analysis failed");
    }
    return await res.json();
  } catch (err) {
    throw _wrapAbort(err);
  }
}

export async function analyzeMultiviewStream(captures, prefs = {}, onProgress, signal) {
  const fd = new FormData();
  for (const view of ["front", "left", "right"]) {
    const blob = _extractBlob(captures?.[view]);
    if (!blob) {
      throw new ApiError(`Missing ${view} capture`, 422);
    }
    fd.append(view, blob, `${view}.jpg`);
  }
  fd.append("skin_type", prefs.skin_type ?? "all");
  fd.append("budget_tier", prefs.budget_tier ?? "all");
  fd.append("safety_mode", prefs.safety_mode ?? "standard");

  let res;
  try {
    res = await fetch("/api/analyze-multiview/stream", {
      method: "POST",
      body: fd,
      signal,
    });
  } catch (err) {
    throw _wrapAbort(err);
  }

  if (!res.ok) {
    throw await _parseErrorResponse(res, "Multi-view stream failed");
  }

  if (!res.body) {
    throw new ApiError("Streaming response body unavailable", 500);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult = null;

  const processLine = (rawLine) => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;
    let evt;
    try {
      evt = JSON.parse(trimmed);
    } catch (parseErr) {
      throw new ApiError(`Malformed stream event: ${parseErr.message}`, 500);
    }
    if (evt.type === "progress") {
      onProgress?.(evt);
    } else if (evt.type === "error") {
      throw new ApiError(
        evt.detail || "Analysis failed during processing",
        evt.status_code || 500
      );
    } else if (evt.type === "complete") {
      finalResult = evt.result;
      onProgress?.(evt);
    }
  };

  try {
    while (true) {
      let chunk;
      try {
        chunk = await reader.read();
      } catch (err) {
        throw _wrapAbort(err);
      }

      const { value, done } = chunk;
      if (value) {
        buffer += decoder.decode(value, { stream: !done });
      } else if (done) {
        buffer += decoder.decode();
      }

      const lines = buffer.split(/\r?\n/);
      buffer = done ? "" : (lines.pop() ?? "");

      for (const line of lines) {
        processLine(line);
      }

      if (done) {
        break;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore lock release failures if stream already closed.
    }
  }

  if (!finalResult) {
    throw new ApiError("Analysis stream ended before completion", 500);
  }

  return finalResult;
}

export async function fetchRecommendations(payload = {}, signal) {
  const body = {
    conditions: payload.conditions || [],
    skin_type: payload.skin_type || "all",
    budget_tier: payload.budget_tier || "all",
    safety_mode: payload.safety_mode || "standard",
    ingredient: payload.ingredient || "all",
  };

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      throw await _parseErrorResponse(res, "Recommendation request failed");
    }
    return await res.json();
  } catch (err) {
    throw _wrapAbort(err);
  }
}
