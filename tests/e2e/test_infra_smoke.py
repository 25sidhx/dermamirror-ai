"""Milestone E1 smoke tests verifying fixtures, live server, and simulated camera harness."""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import FIXTURES_DIR, REQUIRED_FIXTURE_VIEWS
from tests.e2e.helpers import (
    assert_no_horizontal_overflow,
    assert_no_overlapping_controls,
    deny_mock_camera,
    set_mock_camera_mirrored,
    set_mock_camera_view,
)


@pytest.mark.smoke
def test_live_server_health(api_client: httpx.Client) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["onnx_model_ready"] is True
    assert data["mediapipe_mesh_ready"] is True
    assert data["product_count"] == 15


@pytest.mark.smoke
def test_fixtures_exist_and_quality_check(api_client: httpx.Client) -> None:
    for name in REQUIRED_FIXTURE_VIEWS:
        fpath = FIXTURES_DIR / f"{name}.jpg"
        assert fpath.exists(), f"Missing fixture: {fpath}"
        assert fpath.stat().st_size > 0, f"Empty fixture: {fpath}"

    for stage, fname in [("front", "front.jpg"), ("left", "left.jpg"), ("right", "right.jpg")]:
        with (FIXTURES_DIR / fname).open("rb") as fh:
            resp = api_client.post(
                "/api/quality-check",
                files={"file": (fname, fh, "image/jpeg")},
                data={"stage": stage, "mirrored": "false"},
            )
        assert resp.status_code == 200
        q = resp.json()
        assert q["face_detected"] is True, f"{fname} failed face detection: {q}"
        assert q["landmark_count"] > 0, f"{fname} had 0 landmarks: {q}"
        assert q["angle_ok"] is True, f"{fname} failed angle_ok for stage={stage}: {q}"
        assert q["is_good"] is True, f"{fname} failed is_good for stage={stage}: {q}"
        assert q["is_ready"] is True, f"{fname} failed is_ready for stage={stage}: {q}"

    # Verify mirrored=true flips yaw_deg sign as expected by CaptureGuideAgent
    with (FIXTURES_DIR / "left.jpg").open("rb") as fh:
        q_mir = api_client.post(
            "/api/quality-check",
            files={"file": ("left.jpg", fh, "image/jpeg")},
            data={"stage": "left", "mirrored": "true"},
        ).json()
    assert q_mir["pose"]["yaw_deg"] < 0
    assert q_mir["is_ready"] is False

    # Verify dark.jpg fails brightness check while detecting face
    with (FIXTURES_DIR / "dark.jpg").open("rb") as fh:
        q_dark = api_client.post(
            "/api/quality-check",
            files={"file": ("dark.jpg", fh, "image/jpeg")},
            data={"stage": "front", "mirrored": "false"},
        ).json()
    assert q_dark["face_detected"] is True
    assert q_dark["brightness"] < 60
    assert q_dark["is_ready"] is False
    assert any("dark" in w.lower() or "light" in w.lower() for w in q_dark["warnings"])

    # Verify blurry.jpg fails sharpness check while detecting face
    with (FIXTURES_DIR / "blurry.jpg").open("rb") as fh:
        q_blur = api_client.post(
            "/api/quality-check",
            files={"file": ("blurry.jpg", fh, "image/jpeg")},
            data={"stage": "front", "mirrored": "false"},
        ).json()
    assert q_blur["face_detected"] is True
    assert q_blur["sharpness"] < 40
    assert q_blur["is_ready"] is False
    assert any("blur" in w.lower() or "steady" in w.lower() for w in q_blur["warnings"])


@pytest.mark.smoke
def test_simulated_camera_chrome_stream_and_controls(desktop_page, live_server_url: str) -> None:
    desktop_page.goto(live_server_url, wait_until="networkidle")

    # 1. Verify enumerateDevices returns mock videoinputs
    video_devices = desktop_page.evaluate(
        """async () => {
            const devs = await navigator.mediaDevices.enumerateDevices();
            return devs.filter((d) => d.kind === "videoinput");
        }"""
    )
    assert len(video_devices) >= 1

    # 2. Verify getUserMedia returns 640x480 live stream with non-black real pixels from front.jpg
    front_sample = desktop_page.evaluate(
        """async () => {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 640 }, height: { ideal: 480 } }
            });
            const v = document.createElement("video");
            v.muted = true;
            v.playsInline = true;
            v.srcObject = stream;
            await v.play();
            const deadline = performance.now() + 5000;
            while (performance.now() < deadline) {
                if (v.videoWidth === 640 && v.videoHeight === 480 && v.readyState >= 2) {
                    const c = document.createElement("canvas");
                    c.width = 640;
                    c.height = 480;
                    const cx = c.getContext("2d");
                    cx.drawImage(v, 0, 0, 640, 480);
                    const data = cx.getImageData(280, 200, 80, 80).data;
                    let sum = 0;
                    const sig = [];
                    for (let i = 0; i < data.length; i += 400) {
                        sum += data[i] + data[i + 1] + data[i + 2];
                        sig.push(data[i], data[i + 1], data[i + 2]);
                    }
                    if (sum > 0) {
                        window.__smokeVideo = v;
                        window.__smokeStream = stream;
                        return { width: v.videoWidth, height: v.videoHeight, readyState: v.readyState, sig };
                    }
                }
                await new Promise((r) => setTimeout(r, 50));
            }
            throw new Error("Timed out waiting for non-black 640x480 mock camera pixels");
        }"""
    )
    assert front_sample["width"] == 640
    assert front_sample["height"] == 480
    assert front_sample["readyState"] >= 2

    # 3. Switch to left.jpg (and mirrored=True horizontal flip) -> pixels change & mirror state updates
    set_mock_camera_mirrored(desktop_page, True)
    set_mock_camera_view(desktop_page, "left")
    left_sample = desktop_page.evaluate(
        """() => {
            const v = window.__smokeVideo;
            const c = document.createElement("canvas");
            c.width = 640;
            c.height = 480;
            const cx = c.getContext("2d");
            cx.drawImage(v, 0, 0, 640, 480);
            const data = cx.getImageData(280, 200, 80, 80).data;
            const sig = [];
            for (let i = 0; i < data.length; i += 400) {
                sig.push(data[i], data[i + 1], data[i + 2]);
            }
            return { sig, state: window.__getMockCameraState() };
        }"""
    )
    assert left_sample["state"]["currentView"] == "left"
    assert left_sample["state"]["mirroredDraw"] is True
    assert left_sample["sig"] != front_sample["sig"]

    # 4. Switch to dark.jpg -> mean luminance < 60
    set_mock_camera_mirrored(desktop_page, False)
    set_mock_camera_view(desktop_page, "dark")
    dark_luma = desktop_page.evaluate(
        """() => {
            const v = window.__smokeVideo;
            const c = document.createElement("canvas");
            c.width = 640;
            c.height = 480;
            const cx = c.getContext("2d");
            cx.drawImage(v, 0, 0, 640, 480);
            const data = cx.getImageData(220, 140, 200, 200).data;
            let total = 0;
            const count = data.length / 4;
            for (let i = 0; i < data.length; i += 4) {
                total += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
            }
            return total / count;
        }"""
    )
    assert dark_luma < 60

    # 5. Stop tracks and re-request getUserMedia (must return live track)
    restarted_state = desktop_page.evaluate(
        """async () => {
            window.__smokeStream.getTracks().forEach((t) => t.stop());
            const s2 = await navigator.mediaDevices.getUserMedia({ video: true });
            const t2 = s2.getVideoTracks()[0];
            const state = t2 ? t2.readyState : "missing";
            s2.getTracks().forEach((t) => t.stop());
            return state;
        }"""
    )
    assert restarted_state == "live"

    # 6. Test denyMockCamera -> NotAllowedError, then restore
    deny_mock_camera(desktop_page, True)
    denied_name = desktop_page.evaluate(
        """async () => {
            try {
                await navigator.mediaDevices.getUserMedia({ video: true });
                return "NO_ERROR";
            } catch (err) {
                return err.name || String(err);
            }
        }"""
    )
    assert denied_name == "NotAllowedError"
    deny_mock_camera(desktop_page, False)

    # 7. Geometry & runtime cleanliness checks (baseline static/index.html lacks favicon link)
    assert_no_horizontal_overflow(desktop_page)
    assert_no_overlapping_controls(desktop_page)
    desktop_page.error_tracker.assert_clean(ignore_favicon=True)


@pytest.mark.smoke
def test_multiview_analysis_smoke(api_client: httpx.Client) -> None:
    with (
        (FIXTURES_DIR / "front.jpg").open("rb") as f_front,
        (FIXTURES_DIR / "left.jpg").open("rb") as f_left,
        (FIXTURES_DIR / "right.jpg").open("rb") as f_right,
    ):
        resp = api_client.post(
            "/api/analyze-multiview",
            files={
                "front": ("front.jpg", f_front, "image/jpeg"),
                "left": ("left.jpg", f_left, "image/jpeg"),
                "right": ("right.jpg", f_right, "image/jpeg"),
            },
            data={"skin_type": "normal", "budget_tier": "all", "safety_mode": "standard"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["metrics"]["zones_evaluated"] > 0
    assert payload["metrics"]["mesh_landmarks"] > 0
    assert len(payload["overall_conditions"]) > 0
    assert len(payload["face_profile"]["region_measurements"]) == 5
    assert len(payload["face_profile"]["symmetry"]) >= 5
    assert len(payload["visual_maps"]) == 4


@pytest.mark.smoke
def test_kiosk_viewport_and_helpers_smoke(kiosk_page, live_server_url: str) -> None:
    kiosk_page.goto(live_server_url, wait_until="networkidle")
    dims = kiosk_page.evaluate("() => ({ w: window.innerWidth, h: window.innerHeight })")
    assert dims == {"w": 1080, "h": 1920}
    assert_no_horizontal_overflow(kiosk_page)
    assert_no_overlapping_controls(kiosk_page)
    kiosk_page.error_tracker.assert_clean(ignore_favicon=True)
