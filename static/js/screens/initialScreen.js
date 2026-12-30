export function mount(container, appContext) {
  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;
  const { camera } = appContext;

  container.innerHTML = `
    <section class="screen-view initial-wrap" aria-label="Face Scan Preview">
      <div class="initial-head">
        <span class="initial-eyebrow">Smart Skin Atelier</span>
        <h1 class="serif initial-title">Clinical Skin Mirror</h1>
        <p class="initial-sub">
          Center your face in even lighting for a guided three-angle scan before viewing your skin report.
        </p>
      </div>

      <div class="mirror-frame mirror-frame--hero">
        <video id="initialVideo" class="mirrored" autoplay playsinline muted></video>
        <div class="mirror-vignette" aria-hidden="true"></div>
        <div class="hero-reticle" aria-hidden="true"></div>

        <div id="initialCameraLoading" class="mirror-fallback" role="status" aria-live="polite">
          <p class="serif mirror-fallback-title">Initializing Mirror Camera</p>
          <p class="mirror-fallback-msg">Preparing live preview...</p>
        </div>

        <div id="initialCameraFallback" class="mirror-fallback" hidden>
          <p id="fallbackTitle" class="serif mirror-fallback-title">Camera Preview Unavailable</p>
          <p id="fallbackMessage" class="mirror-fallback-msg"></p>
          <div class="mirror-fallback-actions">
            <button id="btnRetryCamera" class="btn btn-primary" type="button">Retry Camera</button>
            <label id="fallbackUploadLabel" class="btn btn-ghost">
              Upload Photo
              <input id="fallbackFileInput" type="file" accept="image/*" hidden />
            </label>
          </div>
        </div>
      </div>

      <div class="initial-actions">
        <button id="btnStartFaceScan" class="btn btn-primary btn-hero" type="button">
          Start Face Scan
        </button>
        <button id="btnInitialSwap" class="btn btn-ghost btn-subtle" type="button" hidden>
          Switch Camera
        </button>
        <label id="initialUploadLabel" class="btn btn-ghost btn-subtle">
          Upload Photo
          <input id="initialFileInput" type="file" accept="image/*" hidden />
        </label>
      </div>
    </section>
  `;

  const videoEl = container.querySelector("#initialVideo");
  const loadingEl = container.querySelector("#initialCameraLoading");
  const fallbackEl = container.querySelector("#initialCameraFallback");
  const fallbackTitleEl = container.querySelector("#fallbackTitle");
  const fallbackMsgEl = container.querySelector("#fallbackMessage");
  const btnRetry = container.querySelector("#btnRetryCamera");
  const btnStart = container.querySelector("#btnStartFaceScan");
  const btnSwap = container.querySelector("#btnInitialSwap");
  const initialUploadLabel = container.querySelector("#initialUploadLabel");
  const initialFileInput = container.querySelector("#initialFileInput");
  const fallbackFileInput = container.querySelector("#fallbackFileInput");

  let isMounted = true;
  let cameraReady = false;

  async function syncDeviceSwapVisibility() {
    if (!isMounted || !cameraReady) {
      btnSwap.hidden = true;
      return;
    }
    const devices = await camera.enumerateVideoDevices();
    if (!isMounted) return;
    btnSwap.hidden = devices.length <= 1;
  }

  async function initPreview() {
    if (!isMounted) return;
    cameraReady = false;
    loadingEl.hidden = false;
    fallbackEl.hidden = true;
    videoEl.hidden = false;
    initialUploadLabel.hidden = false;
    appContext.setCameraStatus("warn", "Camera Starting", false);

    try {
      const { preferences } = appContext.getState();
      await camera.start(preferences.deviceId);
      if (!isMounted) return;

      await camera.attachToVideo(videoEl, { mirrored: preferences.mirrored });
      if (!isMounted) return;

      appContext.setPreferences({ deviceId: camera.activeDeviceId });
      cameraReady = true;
      loadingEl.hidden = true;
      fallbackEl.hidden = true;
      initialUploadLabel.hidden = false;
      appContext.setCameraStatus("ok", "Camera Active", true);
      await syncDeviceSwapVisibility();
    } catch (err) {
      if (!isMounted) return;
      cameraReady = false;
      loadingEl.hidden = true;
      videoEl.hidden = true;
      btnSwap.hidden = true;
      fallbackEl.hidden = false;
      initialUploadLabel.hidden = true;

      const isDenied = err?.code === "NotAllowedError";
      fallbackTitleEl.textContent = isDenied
        ? "Camera Permission Needed"
        : "Camera Unavailable";
      fallbackMsgEl.textContent =
        err?.message ||
        "Allow camera access and retry, or upload a front-facing photo.";
      appContext.setCameraStatus(
        "bad",
        isDenied ? "Camera Denied" : "Camera Unavailable",
        false
      );
    }
  }

  function handleUploadedFile(file) {
    if (!file || !isMounted) return;
    camera.stop();
    appContext.setUploadedPhoto(file);
    appContext.navigate("analysis");
  }

  btnStart.addEventListener(
    "click",
    async () => {
      if (camera.isActive() && cameraReady) {
        appContext.navigate("scan");
        return;
      }
      await initPreview();
      if (isMounted && camera.isActive() && cameraReady) {
        appContext.navigate("scan");
      } else if (isMounted && !fallbackEl.hidden) {
        btnRetry.focus();
      }
    },
    { signal }
  );

  btnRetry.addEventListener(
    "click",
    () => {
      initPreview();
    },
    { signal }
  );

  btnSwap.addEventListener(
    "click",
    async () => {
      if (!isMounted) return;
      btnSwap.disabled = true;
      try {
        const { preferences } = appContext.getState();
        const nextId = await camera.swapCamera(videoEl, {
          mirrored: preferences.mirrored,
        });
        if (isMounted) {
          appContext.setPreferences({ deviceId: nextId });
        }
      } catch {
        // Keep current stream if swap fails.
      } finally {
        if (isMounted) btnSwap.disabled = false;
      }
    },
    { signal }
  );

  initialFileInput.addEventListener(
    "change",
    (evt) => {
      const file = evt.target.files?.[0];
      if (file) handleUploadedFile(file);
    },
    { signal }
  );

  fallbackFileInput.addEventListener(
    "change",
    (evt) => {
      const file = evt.target.files?.[0];
      if (file) handleUploadedFile(file);
    },
    { signal }
  );

  initPreview();

  return () => {
    isMounted = false;
    abortCtrl.abort();
    // Detach element without stopping live stream so Initial -> Scan stays seamless.
    camera.detachFromVideo(videoEl);
  };
}
