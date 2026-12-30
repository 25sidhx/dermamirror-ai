export class CameraError extends Error {
  constructor(message, code = "CameraError") {
    super(message);
    this.name = "CameraError";
    this.code = code;
  }
}

function _normalizeCameraError(err) {
  if (err instanceof CameraError) return err;
  const code = err?.name || "CameraError";
  if (code === "NotAllowedError" || code === "PermissionDeniedError") {
    return new CameraError(
      "Camera permission was denied. Allow camera access and retry, or upload a photo.",
      "NotAllowedError"
    );
  }
  if (code === "NotFoundError" || code === "DevicesNotFoundError") {
    return new CameraError(
      "No camera device was found. Connect a camera and retry, or upload a photo.",
      "NotFoundError"
    );
  }
  if (code === "NotReadableError" || code === "TrackStartError") {
    return new CameraError(
      "Camera is currently busy in another app. Close it and retry, or upload a photo.",
      "NotReadableError"
    );
  }
  return new CameraError(
    err?.message || "Unable to initialize camera preview.",
    code
  );
}

export class CameraManager {
  constructor() {
    this.stream = null;
    this.activeDeviceId = null;
    this._captureCanvas = null;
  }

  isActive() {
    return Boolean(
      this.stream &&
        this.stream.getVideoTracks().some((track) => track.readyState === "live")
    );
  }

  async enumerateVideoDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) {
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === "videoinput");
    } catch {
      return [];
    }
  }

  async start(deviceId = null) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new CameraError(
        "Camera streaming is unavailable in this browser. Upload a photo instead.",
        "UnsupportedError"
      );
    }

    if (
      this.isActive() &&
      (deviceId === null || deviceId === this.activeDeviceId)
    ) {
      return this.stream;
    }

    this.stop();

    const videoConstraints = deviceId
      ? {
          deviceId: { exact: deviceId },
          width: { ideal: 640 },
          height: { ideal: 480 },
        }
      : {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        };

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      this.stream = stream;
      const track = stream.getVideoTracks()[0] || null;
      const settings = track?.getSettings?.() || {};
      this.activeDeviceId = settings.deviceId || deviceId || null;
      return stream;
    } catch (err) {
      throw _normalizeCameraError(err);
    }
  }

  async attachToVideo(videoEl, { mirrored = true, timeoutMs = 4000 } = {}) {
    if (!videoEl || !this.stream) return;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.autoplay = true;
    videoEl.classList.toggle("mirrored", Boolean(mirrored));
    videoEl.srcObject = this.stream;

    try {
      await videoEl.play();
    } catch {
      // Autoplay might resolve asynchronously once metadata arrives.
    }

    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      return;
    }

    await new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        videoEl.removeEventListener("loadedmetadata", checkReady);
        videoEl.removeEventListener("loadeddata", checkReady);
        videoEl.removeEventListener("canplay", checkReady);
        clearTimeout(timer);
        resolve();
      };
      const checkReady = () => {
        if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
          done();
        }
      };
      videoEl.addEventListener("loadedmetadata", checkReady);
      videoEl.addEventListener("loadeddata", checkReady);
      videoEl.addEventListener("canplay", checkReady);
      const timer = setTimeout(done, timeoutMs);
    });
  }

  detachFromVideo(videoEl) {
    if (!videoEl) return;
    videoEl.srcObject = null;
  }

  stop() {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore track stop failures.
        }
      }
    }
    this.stream = null;
    this.activeDeviceId = null;
  }

  async swapCamera(videoEl, { mirrored = true } = {}) {
    const devices = await this.enumerateVideoDevices();
    if (devices.length < 2) {
      return this.activeDeviceId;
    }
    const currentIdx = devices.findIndex((d) => d.deviceId === this.activeDeviceId);
    const nextDevice = devices[(currentIdx + 1) % devices.length];
    await this.start(nextDevice.deviceId);
    if (videoEl) {
      await this.attachToVideo(videoEl, { mirrored });
    }
    return this.activeDeviceId;
  }

  async captureFrame(videoEl, maxWidth = 640, quality = 0.9) {
    if (
      !videoEl ||
      videoEl.readyState < 2 ||
      !videoEl.videoWidth ||
      !videoEl.videoHeight
    ) {
      return null;
    }

    const scale = Math.min(1, maxWidth / videoEl.videoWidth);
    const width = Math.max(1, Math.round(videoEl.videoWidth * scale));
    const height = Math.max(1, Math.round(videoEl.videoHeight * scale));

    if (!this._captureCanvas) {
      this._captureCanvas = document.createElement("canvas");
    }
    this._captureCanvas.width = width;
    this._captureCanvas.height = height;

    const ctx = this._captureCanvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(videoEl, 0, 0, width, height);

    const blob = await new Promise((resolve) => {
      this._captureCanvas.toBlob((result) => resolve(result), "image/jpeg", quality);
    });
    if (!blob) return null;

    return { blob, width, height };
  }
}

export function mapCoverPoint(
  px,
  py,
  { probeW, probeH, videoW, videoH, canvasW, canvasH, mirrored }
) {
  const coverScale = Math.max(canvasW / videoW, canvasH / videoH);
  const rw = videoW * coverScale;
  const rh = videoH * coverScale;
  const offsetX = (canvasW - rw) / 2;
  const offsetY = (canvasH - rh) / 2;

  const nx = px / probeW;
  const ny = py / probeH;
  const dx = mirrored ? offsetX + (1 - nx) * rw : offsetX + nx * rw;
  const dy = offsetY + ny * rh;
  return [dx, dy];
}

function _strokePolygon(ctx, points, dims, { close = true, strokeStyle, lineWidth, dash = [] }) {
  if (!Array.isArray(points) || points.length < 2) return;
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.setLineDash(dash);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const [dx, dy] = mapCoverPoint(points[i][0], points[i][1], dims);
    if (i === 0) ctx.moveTo(dx, dy);
    else ctx.lineTo(dx, dy);
  }
  if (close) ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

export function drawFaceMeshOverlay(
  canvas,
  videoEl,
  overlayPolygons,
  { probeW, probeH, mirrored = true, isReady = false } = {}
) {
  if (!canvas) return;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  if (!cw || !ch) return;

  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.max(1, Math.round(cw * dpr));
  const targetH = Math.max(1, Math.round(ch * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  if (
    !overlayPolygons ||
    !overlayPolygons.face_oval ||
    !videoEl?.videoWidth ||
    !videoEl?.videoHeight ||
    !probeW ||
    !probeH
  ) {
    return;
  }

  const dims = {
    probeW,
    probeH,
    videoW: videoEl.videoWidth,
    videoH: videoEl.videoHeight,
    canvasW: cw,
    canvasH: ch,
    mirrored: Boolean(mirrored),
  };

  const ovalColor = isReady
    ? "rgba(74, 222, 128, 0.94)"
    : "rgba(250, 247, 242, 0.84)";
  const zoneColor = isReady
    ? "rgba(74, 222, 128, 0.56)"
    : "rgba(230, 221, 208, 0.62)";
  const underEyeColor = isReady
    ? "rgba(134, 239, 172, 0.72)"
    : "rgba(212, 184, 149, 0.75)";

  _strokePolygon(ctx, overlayPolygons.face_oval, dims, {
    close: true,
    strokeStyle: ovalColor,
    lineWidth: 2.2,
  });

  for (const key of ["forehead", "left_cheek", "right_cheek"]) {
    if (overlayPolygons[key]) {
      _strokePolygon(ctx, overlayPolygons[key], dims, {
        close: true,
        strokeStyle: zoneColor,
        lineWidth: 1.4,
      });
    }
  }

  for (const key of ["left_under_eye", "right_under_eye"]) {
    if (overlayPolygons[key]) {
      _strokePolygon(ctx, overlayPolygons[key], dims, {
        close: true,
        strokeStyle: underEyeColor,
        lineWidth: 1.3,
        dash: [4, 3],
      });
    }
  }
}

export const camera = new CameraManager();
