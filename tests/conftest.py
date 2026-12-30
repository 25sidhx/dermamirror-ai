"""Session-wide live server, HTTP client, Playwright Chrome, and mock camera fixtures.

Compatible with C:\\Python314\\python.exe -m pytest while launching app_local:app
inside the project's .venv Python interpreter.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Generator

import httpx
import pytest
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
REQUIRED_FIXTURE_VIEWS = ("front", "left", "right", "dark", "blurry")


@dataclass
class ErrorTracker:
    """Collects runtime browser console errors, uncaught pageerrors, HTTP>=400, and failed requests."""

    raw_console_errors: list[dict] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    http_errors: list[dict] = field(default_factory=list)
    request_failures: list[dict] = field(default_factory=list)

    def attach(self, page: Page) -> None:
        def _on_console(msg) -> None:
            if msg.type == "error":
                loc = msg.location or {}
                self.raw_console_errors.append(
                    {
                        "text": msg.text,
                        "url": loc.get("url", ""),
                        "line": loc.get("lineNumber", 0),
                    }
                )

        def _on_pageerror(exc) -> None:
            self.page_errors.append(str(exc))

        def _on_response(res) -> None:
            if res.status >= 400:
                self.http_errors.append({"status": res.status, "url": res.url})

        def _on_requestfailed(req) -> None:
            self.request_failures.append(
                {"url": req.url, "failure": str(req.failure or "")}
            )

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("response", _on_response)
        page.on("requestfailed", _on_requestfailed)

    @staticmethod
    def _is_favicon_url(url: str) -> bool:
        path = url.split("?", 1)[0].split("#", 1)[0]
        return path.endswith("/favicon.ico")

    def console_errors(self, ignore_favicon: bool = False) -> list[dict]:
        if not ignore_favicon:
            return list(self.raw_console_errors)
        return [
            err
            for err in self.raw_console_errors
            if not self._is_favicon_url(str(err.get("url", "")))
        ]

    def filtered_http_errors(self, ignore_favicon: bool = False) -> list[dict]:
        if not ignore_favicon:
            return list(self.http_errors)
        return [
            err
            for err in self.http_errors
            if not self._is_favicon_url(str(err.get("url", "")))
        ]

    def filtered_request_failures(self, ignore_favicon: bool = False) -> list[dict]:
        if not ignore_favicon:
            return list(self.request_failures)
        return [
            err
            for err in self.request_failures
            if not self._is_favicon_url(str(err.get("url", "")))
        ]

    def reset(self) -> None:
        self.raw_console_errors.clear()
        self.page_errors.clear()
        self.http_errors.clear()
        self.request_failures.clear()

    def assert_clean(self, ignore_favicon: bool = False) -> None:
        console = self.console_errors(ignore_favicon=ignore_favicon)
        http_errs = self.filtered_http_errors(ignore_favicon=ignore_favicon)
        req_failures = self.filtered_request_failures(ignore_favicon=ignore_favicon)
        assert not console, f"Console errors recorded: {console}"
        assert not self.page_errors, f"Uncaught page errors recorded: {self.page_errors}"
        assert not http_errs, f"HTTP >= 400 responses recorded: {http_errs}"
        assert not req_failures, f"Request failures recorded: {req_failures}"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="session")
def live_server_url() -> Generator[str, None, None]:
    if not VENV_PYTHON.exists():
        pytest.fail(f"Expected .venv Python at {VENV_PYTHON}, but it does not exist.")

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")

    proc = subprocess.Popen(
        [
            str(VENV_PYTHON),
            "-m",
            "uvicorn",
            "app_local:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )

    try:
        deadline = time.monotonic() + 45.0
        last_err = ""
        healthy = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr_file.seek(0)
                stderr_tail = stderr_file.read()[-3000:]
                pytest.fail(
                    f"uvicorn exited prematurely with code {proc.returncode}.\nStderr:\n{stderr_tail}"
                )
            try:
                resp = httpx.get(f"{base_url}/api/health", timeout=2.0)
                if resp.status_code == 200 and resp.json().get("status") == "ok":
                    healthy = True
                    break
                last_err = f"status={resp.status_code}, body={resp.text[:200]}"
            except Exception as exc:
                last_err = repr(exc)
            time.sleep(0.25)

        if not healthy:
            stderr_file.seek(0)
            stderr_tail = stderr_file.read()[-3000:]
            pytest.fail(
                f"Live server failed health check within 45s ({last_err}).\nStderr:\n{stderr_tail}"
            )

        yield base_url
    finally:
        _terminate_process_tree(proc)
        stderr_file.close()


@pytest.fixture(scope="function")
def api_client(live_server_url: str) -> Generator[httpx.Client, None, None]:
    with httpx.Client(base_url=live_server_url, timeout=60.0) as client:
        yield client


def _load_fixture_data_urls() -> dict[str, str]:
    data_urls: dict[str, str] = {}
    missing: list[str] = []
    for name in REQUIRED_FIXTURE_VIEWS:
        path = FIXTURES_DIR / f"{name}.jpg"
        if not path.exists():
            missing.append(str(path))
            continue
        raw = path.read_bytes()
        data_urls[name] = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    if missing:
        raise FileNotFoundError(f"Missing required test fixtures: {missing}")
    return data_urls


def _build_mock_camera_init_script(view_data_urls: dict[str, str]) -> str:
    payload_json = json.dumps(view_data_urls)
    return f"""
(() => {{
  const VIEW_DATA = {payload_json};
  const WIDTH = 640;
  const HEIGHT = 480;

  const images = {{}};
  const loadPromises = {{}};
  for (const [name, url] of Object.entries(VIEW_DATA)) {{
    const img = new Image();
    images[name] = img;
    loadPromises[name] = new Promise((resolve) => {{
      img.onload = () => {{
        if (typeof img.decode === "function") {{
          img.decode().catch(() => {{}}).finally(resolve);
        }} else {{
          resolve();
        }}
      }};
      img.onerror = () => resolve();
    }});
    img.src = url;
  }}

  const canvas = document.createElement("canvas");
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const ctx = canvas.getContext("2d");

  let currentView = "front";
  let mirroredDraw = false;
  let denyCamera = false;
  let activeTrack = null;
  let mockVideoDevices = [
    {{
      deviceId: "mock-cam-front",
      kind: "videoinput",
      label: "Mock Smart Mirror Camera",
      groupId: "mock-group-1",
    }},
    {{
      deviceId: "mock-cam-alt",
      kind: "videoinput",
      label: "Mock Secondary Camera",
      groupId: "mock-group-2",
    }},
  ];

  function drawNow() {{
    if (!ctx) return;
    if (currentView === "blank") {{
      ctx.fillStyle = "#181818";
      ctx.fillRect(0, 0, WIDTH, HEIGHT);
      return;
    }}
    const img = images[currentView];
    if (img && img.complete && img.naturalWidth > 0) {{
      if (mirroredDraw) {{
        ctx.save();
        ctx.translate(WIDTH, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(img, 0, 0, WIDTH, HEIGHT);
        ctx.restore();
      }} else {{
        ctx.drawImage(img, 0, 0, WIDTH, HEIGHT);
      }}
    }}
  }}

  setInterval(drawNow, 67);

  window.__setMockCameraView = async (name) => {{
    if (name !== "blank" && !(name in VIEW_DATA)) {{
      throw new Error(`Unknown mock camera view: ${{name}}`);
    }}
    currentView = name;
    if (name !== "blank") {{
      await loadPromises[name];
    }}
    drawNow();
    setTimeout(drawNow, 16);
    if (activeTrack && typeof activeTrack.requestFrame === "function") {{
      try {{ activeTrack.requestFrame(); }} catch (_) {{}}
    }}
  }};

  window.__setMockCameraMirrored = (flag) => {{
    mirroredDraw = Boolean(flag);
    drawNow();
    setTimeout(drawNow, 16);
    if (activeTrack && typeof activeTrack.requestFrame === "function") {{
      try {{ activeTrack.requestFrame(); }} catch (_) {{}}
    }}
  }};

  window.__denyMockCamera = (flag) => {{
    denyCamera = Boolean(flag);
  }};

  window.__setMockVideoDevices = (devices) => {{
    mockVideoDevices = Array.isArray(devices) ? devices.slice() : [];
  }};

  window.__getMockCameraState = () => ({{
    currentView,
    mirroredDraw,
    denyCamera,
    deviceCount: mockVideoDevices.length,
    views: [...Object.keys(VIEW_DATA), "blank"],
  }});

  const fakeMediaDevices = {{
    async enumerateDevices() {{
      return mockVideoDevices.map((d) => ({{
        deviceId: d.deviceId,
        kind: d.kind || "videoinput",
        label: d.label || "Mock Camera",
        groupId: d.groupId || "mock-group",
        toJSON() {{ return this; }},
      }}));
    }},
    async getUserMedia(constraints) {{
      if (denyCamera) {{
        throw new DOMException("Permission denied", "NotAllowedError");
      }}
      if (mockVideoDevices.length === 0) {{
        throw new DOMException("Requested device not found", "NotFoundError");
      }}
      if (currentView !== "blank") {{
        await loadPromises[currentView];
      }}
      drawNow();
      const stream = canvas.captureStream(15);
      const track = stream.getVideoTracks()[0];
      activeTrack = track || null;
      if (track) {{
        let chosenDeviceId = mockVideoDevices[0].deviceId;
        const videoCfg = constraints && typeof constraints === "object" ? constraints.video : null;
        if (videoCfg && typeof videoCfg === "object" && videoCfg.deviceId) {{
          const reqId = typeof videoCfg.deviceId === "string"
            ? videoCfg.deviceId
            : (videoCfg.deviceId.exact || videoCfg.deviceId.ideal);
          if (reqId) {{
            chosenDeviceId = reqId;
          }}
        }}
        const origSettings = typeof track.getSettings === "function"
          ? track.getSettings.bind(track)
          : () => ({{}});
        track.getSettings = () => ({{
          ...origSettings(),
          width: WIDTH,
          height: HEIGHT,
          deviceId: chosenDeviceId,
          facingMode: "user",
        }});
        if (typeof track.requestFrame === "function") {{
          try {{ track.requestFrame(); }} catch (_) {{}}
        }}
      }}
      drawNow();
      setTimeout(drawNow, 20);
      setTimeout(drawNow, 50);
      return stream;
    }},
    addEventListener() {{}},
    removeEventListener() {{}},
    dispatchEvent() {{ return true; }},
  }};

  Object.defineProperty(navigator, "mediaDevices", {{
    configurable: true,
    get: () => fakeMediaDevices,
  }});
}})();
"""


@pytest.fixture(scope="session")
def view_data_urls() -> dict[str, str]:
    return _load_fixture_data_urls()


@pytest.fixture(scope="session")
def playwright_browser() -> Generator[Browser, None, None]:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
            ],
        )
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture(scope="function")
def create_tracked_page(
    playwright_browser: Browser,
    view_data_urls: dict[str, str],
) -> Generator[Callable[[dict[str, int]], Page], None, None]:
    contexts: list[BrowserContext] = []
    init_script = _build_mock_camera_init_script(view_data_urls)

    def _factory(viewport: dict[str, int]) -> Page:
        context = playwright_browser.new_context(viewport=viewport)
        context.add_init_script(init_script)
        contexts.append(context)
        page = context.new_page()
        tracker = ErrorTracker()
        tracker.attach(page)
        page.error_tracker = tracker  # type: ignore[attr-defined]
        return page

    try:
        yield _factory
    finally:
        for ctx in contexts:
            try:
                ctx.close()
            except Exception:
                pass


@pytest.fixture(scope="function")
def desktop_page(create_tracked_page: Callable[[dict[str, int]], Page]) -> Page:
    return create_tracked_page({"width": 1440, "height": 900})


@pytest.fixture(scope="function")
def kiosk_page(create_tracked_page: Callable[[dict[str, int]], Page]) -> Page:
    return create_tracked_page({"width": 1080, "height": 1920})
