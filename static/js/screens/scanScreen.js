import { checkQuality } from "../api.js";
import { drawFaceMeshOverlay } from "../camera.js";

const STAGES = ["front", "left", "right"];

const STAGE_META = {
  front: {
    stepNum: 1,
    chipLabel: "1. Front",
    bannerLabel: "Step 1 / 3 · Front Face",
    captureLabel: "Capture Front",
    retakeLabel: "Retake Front",
    thumbLabel: "Front",
    defaultCue: "Look straight at the mirror camera",
    arrow: "●",
  },
  left: {
    stepNum: 2,
    chipLabel: "2. Left",
    bannerLabel: "Step 2 / 3 · Left Profile",
    captureLabel: "Capture Left",
    retakeLabel: "Retake Left",
    thumbLabel: "Left",
    defaultCue: "Turn your head gently to your left",
    arrow: "←",
  },
  right: {
    stepNum: 3,
    chipLabel: "3. Right",
    bannerLabel: "Step 3 / 3 · Right Profile",
    captureLabel: "Capture Right",
    retakeLabel: "Retake Right",
    thumbLabel: "Right",
    defaultCue: "Turn your head gently to your right",
    arrow: "→",
  },
};

export function mount(container, appContext) {
  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;
  const { camera } = appContext;

  container.innerHTML = `
    <section class="screen-view scan-shell" aria-label="Guided Three-View Face Capture">
      <div class="stepper" role="list" aria-label="Capture Steps">
        <div id="stepChipFront" class="step-chip active" role="listitem" aria-current="step">
          <span>1. Front</span>
          <span class="step-chip-state">Active</span>
        </div>
        <div id="stepChipLeft" class="step-chip" role="listitem">
          <span>2. Left</span>
          <span class="step-chip-state">Pending</span>
        </div>
        <div id="stepChipRight" class="step-chip" role="listitem">
          <span>3. Right</span>
          <span class="step-chip-state">Pending</span>
        </div>
      </div>

      <div class="scan-stage-grid">
        <div class="scan-viewport-col">
          <div id="scanMirrorFrame" class="mirror-frame mirror-frame--scan">
            <video id="scanVideo" class="mirrored" autoplay playsinline muted></video>
            <canvas id="meshCanvas" aria-hidden="true"></canvas>
            <div class="mirror-vignette" aria-hidden="true"></div>

            <div class="hud-top">
              <div class="hud-stage-badge">
                <svg class="face-ring-svg" viewBox="0 0 40 40" aria-hidden="true">
                  <path id="arcFront" class="ring-arc active" d="M 10 7 A 16 16 0 0 1 30 7" />
                  <path id="arcLeft" class="ring-arc" d="M 6 12 A 16 16 0 0 0 11 33" />
                  <path id="arcRight" class="ring-arc" d="M 34 12 A 16 16 0 0 1 29 33" />
                </svg>
                <span id="hudStageText">Step 1 / 3 · Front Face</span>
              </div>
              <span id="autoStatusBadge" class="hud-auto-badge">Auto: 0 / 2</span>
            </div>

            <div class="hud-coach" aria-live="polite">
              <div class="hud-coach-main">
                <span id="coachMessage">Look straight at the mirror camera</span>
                <span id="coachArrow" aria-hidden="true">●</span>
              </div>
              <div id="coachSub" class="hud-coach-sub">Align face inside the frame and keep steady</div>
              <div id="coachWarnings" class="hud-warnings"></div>
            </div>

            <div id="scanCameraFallback" class="mirror-fallback" hidden>
              <p class="serif mirror-fallback-title">Camera Interrupted</p>
              <p id="scanFallbackMsg" class="mirror-fallback-msg">
                Unable to access live camera stream. Retry camera or return to the start screen.
              </p>
              <div class="mirror-fallback-actions">
                <button id="btnScanRetryCam" class="btn btn-primary" type="button">Retry Camera</button>
                <button id="btnScanBackHome" class="btn btn-ghost" type="button">Back</button>
              </div>
            </div>
          </div>

          <div id="scanCompleteBanner" class="scan-complete-banner" hidden>
            <span class="scan-complete-text">All 3 angles captured. Retake any view or proceed now.</span>
            <button id="btnProceedNow" class="btn btn-primary btn-sm" type="button">Proceed</button>
          </div>
        </div>

        <aside class="scan-rail" aria-label="Capture Controls and Live Guidance">
          <div class="panel-card">
            <div class="panel-heading">
              <span class="panel-title">Live Frame Guidance</span>
              <span id="overallReadyBadge" class="pill warn">Aligning</span>
            </div>

            <div class="meter-list">
              <div class="meter-row">
                <div class="meter-head">
                  <span>Lighting</span>
                  <span id="lightStatus" class="meter-status warn">Checking</span>
                </div>
                <div class="meter-track">
                  <div id="lightFill" class="meter-fill warn" style="width: 0%"></div>
                </div>
              </div>

              <div class="meter-row">
                <div class="meter-head">
                  <span>Sharpness</span>
                  <span id="sharpStatus" class="meter-status warn">Checking</span>
                </div>
                <div class="meter-track">
                  <div id="sharpFill" class="meter-fill warn" style="width: 0%"></div>
                </div>
              </div>

              <div class="meter-row">
                <div class="meter-head">
                  <span>Positioning</span>
                  <span id="posStatus" class="meter-status warn">Checking</span>
                </div>
                <div class="meter-track">
                  <div id="posFill" class="meter-fill warn" style="width: 0%"></div>
                </div>
              </div>
            </div>

            <div class="pose-grid">
              <div class="pose-cell">
                <span class="pose-label">Yaw</span>
                <span id="poseYaw" class="pose-val">--</span>
              </div>
              <div class="pose-cell">
                <span class="pose-label">Pitch</span>
                <span id="posePitch" class="pose-val">--</span>
              </div>
              <div class="pose-cell">
                <span class="pose-label">Roll</span>
                <span id="poseRoll" class="pose-val">--</span>
              </div>
            </div>
          </div>

          <div class="panel-card">
            <div class="panel-heading">
              <span class="panel-title">Captured Angles</span>
              <span id="captureCountText" class="mono" style="font-size: 0.76rem; color: var(--muted);">0 / 3</span>
            </div>

            <div class="thumbs-row">
              <div id="thumbCardFront" class="thumb-card active">
                <div class="thumb-frame">
                  <span id="thumbEmptyFront">1</span>
                  <img id="thumbImgFront" alt="Front capture preview" hidden />
                </div>
                <div class="thumb-meta">
                  <span>Front</span>
                  <span id="thumbStateFront" class="mono">Next</span>
                </div>
                <button id="btnRetakeFront" class="btn btn-ghost thumb-retake" type="button" disabled>
                  Retake Front
                </button>
              </div>

              <div id="thumbCardLeft" class="thumb-card">
                <div class="thumb-frame">
                  <span id="thumbEmptyLeft">2</span>
                  <img id="thumbImgLeft" alt="Left profile capture preview" hidden />
                </div>
                <div class="thumb-meta">
                  <span>Left</span>
                  <span id="thumbStateLeft" class="mono">--</span>
                </div>
                <button id="btnRetakeLeft" class="btn btn-ghost thumb-retake" type="button" disabled>
                  Retake Left
                </button>
              </div>

              <div id="thumbCardRight" class="thumb-card">
                <div class="thumb-frame">
                  <span id="thumbEmptyRight">3</span>
                  <img id="thumbImgRight" alt="Right profile capture preview" hidden />
                </div>
                <div class="thumb-meta">
                  <span>Right</span>
                  <span id="thumbStateRight" class="mono">--</span>
                </div>
                <button id="btnRetakeRight" class="btn btn-ghost thumb-retake" type="button" disabled>
                  Retake Right
                </button>
              </div>
            </div>
          </div>

          <div class="scan-controls">
            <div class="scan-toggles">
              <button id="btnMirrorToggle" class="toggle-chip" type="button" aria-pressed="true">
                Mirror: On
              </button>
              <button id="btnAutoToggle" class="toggle-chip" type="button" aria-pressed="true">
                Auto-Capture: On
              </button>
            </div>

            <div class="scan-actions-row">
              <button id="btnCaptureStage" class="btn btn-primary" type="button">
                Capture Front
              </button>
              <button id="btnScanSwapCam" class="btn btn-ghost btn-subtle" type="button" hidden>
                Switch Camera
              </button>
              <button id="btnExitScan" class="btn btn-ghost btn-subtle" type="button">
                Cancel
              </button>
            </div>
          </div>
        </aside>
      </div>
    </section>
  `;

  const mirrorFrameEl = container.querySelector("#scanMirrorFrame");
  const videoEl = container.querySelector("#scanVideo");
  const canvasEl = container.querySelector("#meshCanvas");
  const fallbackEl = container.querySelector("#scanCameraFallback");
  const fallbackMsgEl = container.querySelector("#scanFallbackMsg");
  const btnRetryCam = container.querySelector("#btnScanRetryCam");
  const btnBackHome = container.querySelector("#btnScanBackHome");

  const hudStageText = container.querySelector("#hudStageText");
  const autoStatusBadge = container.querySelector("#autoStatusBadge");
  const coachMessage = container.querySelector("#coachMessage");
  const coachArrow = container.querySelector("#coachArrow");
  const coachSub = container.querySelector("#coachSub");
  const coachWarnings = container.querySelector("#coachWarnings");

  const overallReadyBadge = container.querySelector("#overallReadyBadge");
  const lightStatus = container.querySelector("#lightStatus");
  const lightFill = container.querySelector("#lightFill");
  const sharpStatus = container.querySelector("#sharpStatus");
  const sharpFill = container.querySelector("#sharpFill");
  const posStatus = container.querySelector("#posStatus");
  const posFill = container.querySelector("#posFill");
  const poseYaw = container.querySelector("#poseYaw");
  const posePitch = container.querySelector("#posePitch");
  const poseRoll = container.querySelector("#poseRoll");

  const captureCountText = container.querySelector("#captureCountText");
  const completeBanner = container.querySelector("#scanCompleteBanner");
  const btnProceedNow = container.querySelector("#btnProceedNow");

  const btnMirrorToggle = container.querySelector("#btnMirrorToggle");
  const btnAutoToggle = container.querySelector("#btnAutoToggle");
  const btnCaptureStage = container.querySelector("#btnCaptureStage");
  const btnScanSwapCam = container.querySelector("#btnScanSwapCam");
  const btnExitScan = container.querySelector("#btnExitScan");

  const stepChips = {
    front: container.querySelector("#stepChipFront"),
    left: container.querySelector("#stepChipLeft"),
    right: container.querySelector("#stepChipRight"),
  };
  const ringArcs = {
    front: container.querySelector("#arcFront"),
    left: container.querySelector("#arcLeft"),
    right: container.querySelector("#arcRight"),
  };
  const thumbUI = {
    front: {
      card: container.querySelector("#thumbCardFront"),
      empty: container.querySelector("#thumbEmptyFront"),
      img: container.querySelector("#thumbImgFront"),
      state: container.querySelector("#thumbStateFront"),
      retake: container.querySelector("#btnRetakeFront"),
    },
    left: {
      card: container.querySelector("#thumbCardLeft"),
      empty: container.querySelector("#thumbEmptyLeft"),
      img: container.querySelector("#thumbImgLeft"),
      state: container.querySelector("#thumbStateLeft"),
      retake: container.querySelector("#btnRetakeLeft"),
    },
    right: {
      card: container.querySelector("#thumbCardRight"),
      empty: container.querySelector("#thumbEmptyRight"),
      img: container.querySelector("#thumbImgRight"),
      state: container.querySelector("#thumbStateRight"),
      retake: container.querySelector("#btnRetakeRight"),
    },
  };

  let isMounted = true;
  let currentStageIdx = _findInitialStageIndex();
  let readyStreak = 0;
  let isCapturing = false;
  let pollTimer = null;
  let pollAbort = null;
  let proceedTimer = null;
  let lastOverlay = null;

  function _findInitialStageIndex() {
    const { captures } = appContext.getState();
    const idx = STAGES.findIndex((s) => !captures[s]?.blob);
    return idx === -1 ? 0 : idx;
  }

  function _allCaptured() {
    const { captures } = appContext.getState();
    return STAGES.every((s) => Boolean(captures[s]?.blob));
  }

  function _currentStage() {
    return STAGES[currentStageIdx] || "front";
  }

  function cancelProceedTimer() {
    if (proceedTimer !== null) {
      clearTimeout(proceedTimer);
      proceedTimer = null;
    }
  }

  function cancelPendingPoll() {
    if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    if (pollAbort) {
      pollAbort.abort();
      pollAbort = null;
    }
  }

  function redrawOverlay() {
    const { preferences } = appContext.getState();
    if (!lastOverlay) {
      drawFaceMeshOverlay(canvasEl, videoEl, null, {
        mirrored: preferences.mirrored,
      });
      return;
    }
    drawFaceMeshOverlay(canvasEl, videoEl, lastOverlay.overlayPolygons, {
      probeW: lastOverlay.probeW,
      probeH: lastOverlay.probeH,
      mirrored: preferences.mirrored,
      isReady: lastOverlay.isReady,
    });
  }

  function resetMeters() {
    overallReadyBadge.className = "pill warn";
    overallReadyBadge.textContent = "Aligning";
    for (const [el, fill] of [
      [lightStatus, lightFill],
      [sharpStatus, sharpFill],
      [posStatus, posFill],
    ]) {
      el.className = "meter-status warn";
      el.textContent = "Checking";
      fill.className = "meter-fill warn";
      fill.style.width = "0%";
    }
    poseYaw.textContent = "--";
    posePitch.textContent = "--";
    poseRoll.textContent = "--";
    coachWarnings.replaceChildren();
  }

  function renderStageUI() {
    const { captures, preferences } = appContext.getState();
    const activeStage = _currentStage();
    const meta = STAGE_META[activeStage];
    const allDone = _allCaptured();
    const capturedCount = STAGES.filter((s) => Boolean(captures[s]?.blob)).length;

    hudStageText.textContent = meta.bannerLabel;
    coachArrow.textContent = meta.arrow;
    if (!lastOverlay) {
      coachMessage.textContent = meta.defaultCue;
      coachSub.textContent = "Hold steady in even front lighting";
    }

    btnCaptureStage.textContent = meta.captureLabel;
    btnCaptureStage.disabled = allDone || !camera.isActive();

    captureCountText.textContent = `${capturedCount} / 3`;
    completeBanner.hidden = !allDone;

    btnMirrorToggle.setAttribute("aria-pressed", String(preferences.mirrored));
    btnMirrorToggle.textContent = `Mirror: ${preferences.mirrored ? "On" : "Off"}`;
    videoEl.classList.toggle("mirrored", Boolean(preferences.mirrored));

    btnAutoToggle.setAttribute("aria-pressed", String(preferences.auto_capture));
    btnAutoToggle.textContent = `Auto-Capture: ${preferences.auto_capture ? "On" : "Off"}`;
    autoStatusBadge.textContent = preferences.auto_capture
      ? `Auto: ${readyStreak} / 2`
      : "Manual";
    autoStatusBadge.classList.toggle("ready", preferences.auto_capture && readyStreak >= 2);

    for (const stage of STAGES) {
      const cap = captures[stage];
      const isCaptured = Boolean(cap?.blob);
      const isActive = !allDone && stage === activeStage;

      const chip = stepChips[stage];
      chip.classList.toggle("active", isActive);
      chip.classList.toggle("done", isCaptured);
      if (isActive) {
        chip.setAttribute("aria-current", "step");
      } else {
        chip.removeAttribute("aria-current");
      }
      chip.querySelector(".step-chip-state").textContent = isCaptured
        ? "Captured"
        : isActive
          ? "Active"
          : "Pending";

      const arc = ringArcs[stage];
      arc.classList.toggle("done", isCaptured);
      arc.classList.toggle("active", isActive && !isCaptured);

      const t = thumbUI[stage];
      t.card.classList.toggle("active", isActive);
      t.card.classList.toggle("done", isCaptured);
      t.retake.disabled = !isCaptured;
      t.state.textContent = isCaptured ? "Ready" : isActive ? "Next" : "--";

      if (isCaptured && cap.objectUrl) {
        if (t.img.getAttribute("src") !== cap.objectUrl) {
          t.img.src = cap.objectUrl;
        }
        t.img.classList.toggle("mirrored", Boolean(preferences.mirrored));
        t.img.hidden = false;
        t.empty.hidden = true;
      } else {
        t.img.removeAttribute("src");
        t.img.hidden = true;
        t.empty.hidden = false;
      }
    }
  }

  function applyQualityTelemetry(q) {
    const brightness = Number(q.brightness ?? 0);
    const sharpness = Number(q.sharpness ?? 0);
    const area = Number(q.face_area_ratio ?? 0);
    const faceDetected = Boolean(q.face_detected);
    const angleOk = Boolean(q.angle_ok);
    const isReady = Boolean(q.is_ready);

    // Lighting (CaptureGuideAgent: 60 <= brightness <= 220)
    const lightPct = Math.max(4, Math.min(100, Math.round((brightness / 255) * 100)));
    lightFill.style.width = `${lightPct}%`;
    if (brightness < 60) {
      lightStatus.className = "meter-status bad";
      lightStatus.textContent = "Too Dark";
      lightFill.className = "meter-fill bad";
    } else if (brightness > 220) {
      lightStatus.className = "meter-status bad";
      lightStatus.textContent = "Glare";
      lightFill.className = "meter-fill bad";
    } else {
      lightStatus.className = "meter-status ok";
      lightStatus.textContent = "Balanced";
      lightFill.className = "meter-fill ok";
    }

    // Sharpness (CaptureGuideAgent: sharpness >= 40)
    const sharpPct = Math.max(4, Math.min(100, Math.round((sharpness / 150) * 100)));
    sharpFill.style.width = `${sharpPct}%`;
    if (sharpness < 40) {
      sharpStatus.className = "meter-status warn";
      sharpStatus.textContent = "Hold Steady";
      sharpFill.className = "meter-fill warn";
    } else {
      sharpStatus.className = "meter-status ok";
      sharpStatus.textContent = "Crisp";
      sharpFill.className = "meter-fill ok";
    }

    // Positioning (CaptureGuideAgent: face_detected && face_area_ratio >= 0.05 && angle_ok)
    if (!faceDetected) {
      posStatus.className = "meter-status bad";
      posStatus.textContent = "No Face";
      posFill.className = "meter-fill bad";
      posFill.style.width = "10%";
    } else if (area < 0.05) {
      posStatus.className = "meter-status warn";
      posStatus.textContent = "Move Closer";
      posFill.className = "meter-fill warn";
      posFill.style.width = `${Math.max(20, Math.round((area / 0.18) * 100))}%`;
    } else if (!angleOk) {
      posStatus.className = "meter-status warn";
      posStatus.textContent = "Adjust Angle";
      posFill.className = "meter-fill warn";
      posFill.style.width = "62%";
    } else {
      posStatus.className = "meter-status ok";
      posStatus.textContent = "Aligned";
      posFill.className = "meter-fill ok";
      posFill.style.width = "100%";
    }

    const pose = q.pose || {};
    poseYaw.textContent =
      faceDetected && typeof pose.yaw_deg === "number"
        ? `${pose.yaw_deg.toFixed(0)}°`
        : "--";
    posePitch.textContent =
      faceDetected && typeof pose.pitch_deg === "number"
        ? `${pose.pitch_deg.toFixed(0)}°`
        : "--";
    poseRoll.textContent =
      faceDetected && typeof pose.roll_deg === "number"
        ? `${pose.roll_deg.toFixed(0)}°`
        : "--";

    overallReadyBadge.className = isReady ? "pill ok" : "pill warn";
    overallReadyBadge.textContent = isReady ? "Ready" : "Adjust";

    coachMessage.textContent = q.guidance || STAGE_META[_currentStage()].defaultCue;
    coachSub.textContent = q.instruction || "Align face inside the frame";

    coachWarnings.replaceChildren();
    const warnings = Array.isArray(q.warnings) ? q.warnings.slice(0, 2) : [];
    for (const msg of warnings) {
      const chip = document.createElement("span");
      chip.className = "hud-warning-chip";
      chip.textContent = msg;
      coachWarnings.appendChild(chip);
    }
  }

  function proceedToAnalysis() {
    cancelProceedTimer();
    cancelPendingPoll();
    if (!isMounted || !_allCaptured()) return;
    camera.stop();
    appContext.navigate("analysis");
  }

  async function captureCurrentStage(expectedStage = _currentStage(), qualitySnapshot = null) {
    if (!isMounted || isCapturing) return;
    if (_allCaptured() || expectedStage !== _currentStage()) return;
    if (!camera.isActive() || videoEl.readyState < 2 || !videoEl.videoWidth) return;

    isCapturing = true;
    btnCaptureStage.disabled = true;

    try {
      const frame = await camera.captureFrame(videoEl, 640, 0.92);
      if (!isMounted || !frame || expectedStage !== _currentStage()) return;

      appContext.setCapture(expectedStage, {
        blob: frame.blob,
        quality: qualitySnapshot,
      });

      readyStreak = 0;
      lastOverlay = null;
      resetMeters();
      redrawOverlay();

      const { captures } = appContext.getState();
      const nextMissing = STAGES.findIndex((s) => !captures[s]?.blob);

      if (nextMissing === -1) {
        renderStageUI();
        cancelProceedTimer();
        proceedTimer = setTimeout(() => {
          proceedToAnalysis();
        }, 1100);
      } else {
        currentStageIdx = nextMissing;
        renderStageUI();
        schedulePoll(60);
      }
    } finally {
      isCapturing = false;
      if (isMounted) {
        btnCaptureStage.disabled = _allCaptured() || !camera.isActive();
      }
    }
  }

  function schedulePoll(delayMs = 450) {
    cancelPendingPoll();
    if (!isMounted || _allCaptured() || !camera.isActive()) return;
    pollTimer = setTimeout(() => {
      runQualityPoll();
    }, delayMs);
  }

  async function runQualityPoll() {
    if (!isMounted || _allCaptured() || !camera.isActive()) return;

    if (videoEl.readyState < 2 || !videoEl.videoWidth) {
      schedulePoll(200);
      return;
    }

    const stage = _currentStage();
    const { preferences } = appContext.getState();
    const probe = await camera.captureFrame(videoEl, 320, 0.8);
    if (!isMounted || !probe || stage !== _currentStage() || _allCaptured()) {
      return;
    }

    pollAbort = new AbortController();
    const combinedSignal = AbortSignal.any
      ? AbortSignal.any([signal, pollAbort.signal])
      : pollAbort.signal;

    try {
      const q = await checkQuality(
        probe.blob,
        stage,
        preferences.mirrored,
        combinedSignal
      );
      if (!isMounted || stage !== _currentStage() || _allCaptured()) return;

      lastOverlay = {
        overlayPolygons: q.overlay_polygons || null,
        probeW: probe.width,
        probeH: probe.height,
        isReady: Boolean(q.is_ready),
      };
      redrawOverlay();
      applyQualityTelemetry(q);

      if (q.is_ready) {
        readyStreak += 1;
      } else {
        readyStreak = 0;
      }
      renderStageUI();

      if (preferences.auto_capture && readyStreak >= 2 && !isCapturing) {
        await captureCurrentStage(stage, q);
        return;
      }

      schedulePoll(420);
    } catch (err) {
      if (!isMounted || err?.isAborted || err?.name === "AbortError") {
        return;
      }
      schedulePoll(650);
    }
  }

  async function ensureCameraStream() {
    if (!isMounted) return;
    fallbackEl.hidden = true;
    videoEl.hidden = false;

    try {
      const { preferences } = appContext.getState();
      await camera.start(preferences.deviceId);
      if (!isMounted) return;

      await camera.attachToVideo(videoEl, { mirrored: preferences.mirrored });
      if (!isMounted) return;

      appContext.setPreferences({ deviceId: camera.activeDeviceId });
      appContext.setCameraStatus("ok", "Camera Active", true);

      const devices = await camera.enumerateVideoDevices();
      if (isMounted) {
        btnScanSwapCam.hidden = devices.length <= 1;
      }

      renderStageUI();
      schedulePoll(100);
    } catch (err) {
      if (!isMounted) return;
      videoEl.hidden = true;
      fallbackEl.hidden = false;
      fallbackMsgEl.textContent =
        err?.message || "Camera access failed. Retry camera or return to start.";
      appContext.setCameraStatus("bad", "Camera Unavailable", false);
      renderStageUI();
    }
  }

  function handleRetake(stage) {
    if (!isMounted || isCapturing) return;
    cancelProceedTimer();
    cancelPendingPoll();
    appContext.clearCapture(stage);
    currentStageIdx = STAGES.indexOf(stage);
    readyStreak = 0;
    lastOverlay = null;
    resetMeters();
    redrawOverlay();
    renderStageUI();
    schedulePoll(80);
  }

  for (const stage of STAGES) {
    thumbUI[stage].retake.addEventListener(
      "click",
      () => {
        handleRetake(stage);
      },
      { signal }
    );
  }

  btnCaptureStage.addEventListener(
    "click",
    () => {
      captureCurrentStage(_currentStage(), null);
    },
    { signal }
  );

  btnProceedNow.addEventListener(
    "click",
    () => {
      proceedToAnalysis();
    },
    { signal }
  );

  btnMirrorToggle.addEventListener(
    "click",
    () => {
      const { preferences } = appContext.getState();
      const next = !preferences.mirrored;
      appContext.setPreferences({ mirrored: next });
      readyStreak = 0;
      lastOverlay = null;
      redrawOverlay();
      renderStageUI();
      schedulePoll(60);
    },
    { signal }
  );

  btnAutoToggle.addEventListener(
    "click",
    () => {
      const { preferences } = appContext.getState();
      appContext.setPreferences({ auto_capture: !preferences.auto_capture });
      readyStreak = 0;
      renderStageUI();
    },
    { signal }
  );

  btnScanSwapCam.addEventListener(
    "click",
    async () => {
      if (!isMounted) return;
      btnScanSwapCam.disabled = true;
      cancelPendingPoll();
      try {
        const { preferences } = appContext.getState();
        const nextId = await camera.swapCamera(videoEl, {
          mirrored: preferences.mirrored,
        });
        if (isMounted) {
          appContext.setPreferences({ deviceId: nextId });
          readyStreak = 0;
          lastOverlay = null;
          redrawOverlay();
          schedulePoll(100);
        }
      } catch {
        schedulePoll(300);
      } finally {
        if (isMounted) btnScanSwapCam.disabled = false;
      }
    },
    { signal }
  );

  btnExitScan.addEventListener(
    "click",
    () => {
      appContext.resetScan();
    },
    { signal }
  );

  btnRetryCam.addEventListener(
    "click",
    () => {
      ensureCameraStream();
    },
    { signal }
  );

  btnBackHome.addEventListener(
    "click",
    () => {
      appContext.resetScan();
    },
    { signal }
  );

  let resizeObserver = null;
  if (typeof ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(() => {
      if (isMounted) redrawOverlay();
    });
    resizeObserver.observe(mirrorFrameEl);
  }

  renderStageUI();
  ensureCameraStream();

  return () => {
    isMounted = false;
    cancelProceedTimer();
    cancelPendingPoll();
    abortCtrl.abort();
    if (resizeObserver) {
      resizeObserver.disconnect();
    }
    camera.detachFromVideo(videoEl);
  };
}
