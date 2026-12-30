import { fetchHealth } from "./api.js";
import { camera } from "./camera.js";
import * as initialScreen from "./screens/initialScreen.js";
import * as scanScreen from "./screens/scanScreen.js";
import * as analysisScreen from "./screens/analysisScreen.js";
import * as resultsScreen from "./screens/resultsScreen.js?v=3";
import * as recommendScreen from "./screens/recommendScreen.js?v=4";

const VALID_SCREENS = ["initial", "scan", "analysis", "results", "recommendations"];

const SCREEN_MODULES = {
  initial: initialScreen,
  scan: scanScreen,
  analysis: analysisScreen,
  results: resultsScreen,
  recommendations: recommendScreen,
};

const state = {
  screen: "initial",
  preferences: {
    skin_type: "all",
    budget_tier: "all",
    safety_mode: "standard",
    ingredient: "all",
    mirrored: true,
    auto_capture: true,
    deviceId: null,
  },
  captures: {
    front: null,
    left: null,
    right: null,
  },
  uploadedPhoto: null,
  analysisMode: "multiview",
  analysisResult: null,
  health: null,
};

let currentCleanup = null;
let appRootEl = null;

function _revokeUrl(url) {
  if (typeof url === "string" && url.startsWith("blob:")) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URLs.
    }
  }
}

function _updateStatusPill(pillId, variant, text, pulse = false) {
  const pill = document.getElementById(pillId);
  if (!pill) return;
  pill.className = `pill ${variant || "warn"}`;
  const dot = pill.querySelector(".dot");
  if (dot) {
    dot.classList.toggle("pulse", Boolean(pulse));
  }
  const textEl = pill.querySelector(".status-text");
  if (textEl) {
    textEl.textContent = text;
  }
}

function setCameraStatus(variant, text, pulse = false) {
  _updateStatusPill("camStatusPill", variant, text, pulse);
}

function setSystemStatus(variant, text, pulse = false) {
  _updateStatusPill("sysStatusPill", variant, text, pulse);
}

async function refreshHealth() {
  try {
    const health = await fetchHealth();
    state.health = health;
    if (health?.onnx_model_ready && health?.mediapipe_mesh_ready) {
      const precision = health.model_precision || "ONNX";
      setSystemStatus("ok", `${precision} · 468-Mesh Ready`, false);
    } else {
      setSystemStatus("warn", "Engine Partially Ready", false);
    }
    return health;
  } catch {
    state.health = null;
    setSystemStatus("bad", "Server Offline", false);
    return null;
  }
}

function setPreferences(patch) {
  if (!patch || typeof patch !== "object") return;
  state.preferences = { ...state.preferences, ...patch };
}

function setCapture(stage, input) {
  if (!["front", "left", "right"].includes(stage)) return;
  const prev = state.captures[stage];
  if (prev?.objectUrl) {
    _revokeUrl(prev.objectUrl);
  }
  if (!input) {
    state.captures[stage] = null;
    return;
  }
  const blob = input instanceof Blob ? input : input.blob;
  if (!(blob instanceof Blob)) {
    state.captures[stage] = null;
    return;
  }
  const objectUrl =
    !(input instanceof Blob) && input.objectUrl
      ? input.objectUrl
      : URL.createObjectURL(blob);
  state.captures[stage] = {
    blob,
    objectUrl,
    quality: !(input instanceof Blob) ? (input.quality ?? null) : null,
    capturedAt: Date.now(),
  };
  if (state.uploadedPhoto?.objectUrl) {
    _revokeUrl(state.uploadedPhoto.objectUrl);
  }
  state.uploadedPhoto = null;
  state.analysisMode = "multiview";
}

function clearCapture(stage) {
  if (!["front", "left", "right"].includes(stage)) return;
  const prev = state.captures[stage];
  if (prev?.objectUrl) {
    _revokeUrl(prev.objectUrl);
  }
  state.captures[stage] = null;
}

function setUploadedPhoto(file) {
  clearAllCaptures();
  if (!(file instanceof Blob)) return;
  state.uploadedPhoto = {
    file,
    objectUrl: URL.createObjectURL(file),
    capturedAt: Date.now(),
  };
  state.analysisMode = "single";
}

function clearAllCaptures() {
  for (const stage of ["front", "left", "right"]) {
    clearCapture(stage);
  }
  if (state.uploadedPhoto?.objectUrl) {
    _revokeUrl(state.uploadedPhoto.objectUrl);
  }
  state.uploadedPhoto = null;
}

function setAnalysisResult(result) {
  state.analysisResult = result || null;
}

function _hasRequiredCaptures() {
  const hasThree = Boolean(
    state.captures.front?.blob &&
      state.captures.left?.blob &&
      state.captures.right?.blob
  );
  const hasUpload = Boolean(state.uploadedPhoto?.file);
  return hasThree || hasUpload;
}

function navigate(nextScreen) {
  if (!appRootEl) return;
  let target = VALID_SCREENS.includes(nextScreen) ? nextScreen : "initial";

  if (target === "analysis" && !_hasRequiredCaptures()) {
    target = "initial";
  }
  if (
    (target === "results" || target === "recommendations") &&
    !state.analysisResult
  ) {
    target = "initial";
  }

  if (typeof currentCleanup === "function") {
    try {
      currentCleanup();
    } finally {
      currentCleanup = null;
    }
  }

  appRootEl.replaceChildren();
  state.screen = target;
  document.body.dataset.screen = target;
  appRootEl.dataset.screen = target;

  const mod = SCREEN_MODULES[target];
  const cleanup = mod.mount(appRootEl, appContext);
  currentCleanup = typeof cleanup === "function" ? cleanup : null;

  window.scrollTo(0, 0);
}

function resetScan() {
  camera.stop();
  clearAllCaptures();
  state.analysisResult = null;
  state.analysisMode = "multiview";
  setCameraStatus("warn", "Camera Checking", false);
  navigate("initial");
}

const appContext = {
  camera,
  getState: () => state,
  setPreferences,
  setCapture,
  clearCapture,
  setUploadedPhoto,
  clearAllCaptures,
  setAnalysisResult,
  setCameraStatus,
  setSystemStatus,
  refreshHealth,
  navigate,
  resetScan,
};

function boot() {
  appRootEl = document.getElementById("appRoot");
  if (!appRootEl) return;

  // Always start on Initial Screen regardless of URL hash or query parameters.
  navigate("initial");
  refreshHealth();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
