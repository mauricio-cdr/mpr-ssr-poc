"""
MPR Server-Side Rendering POC — FastAPI + WebSocket + VTK

Provides:
  - REST endpoints to load/unload DICOM volumes
  - WebSocket endpoint for real-time MPR slice streaming
  - REST fallback endpoint for single slice requests
"""

import asyncio
import base64
import json
import logging
import os
import shutil
import tempfile
import time
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .volume_manager import VolumeManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mpr-ssr")

app = FastAPI(
    title="MPR Server-Side Rendering POC",
    description="Renders MPR slices server-side using VTK and streams them via WebSocket",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

volume_manager = VolumeManager()

# Persistent directory for uploaded DICOMs (survives server restarts)
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dicom_data")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
async def auto_load_existing_volumes():
    """On startup, automatically load any DICOM folders already in dicom_data/."""
    if not os.path.isdir(UPLOAD_DIR):
        return
    for name in sorted(os.listdir(UPLOAD_DIR)):
        series_dir = os.path.join(UPLOAD_DIR, name)
        if not os.path.isdir(series_dir):
            continue
        # Skip empty directories
        if not any(os.scandir(series_dir)):
            continue
        try:
            info = volume_manager.load_dicom_directory(name, series_dir)
            logger.info(f"Auto-loaded '{name}': {info['dimensions']} voxels, {info['total_slices']} slices")
        except Exception as e:
            logger.warning(f"Skipped '{name}': {e}")


# ──────────────────────────────────────────────
# REST Endpoints
# ──────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/volumes/upload")
async def upload_dicom_files(
    files: List[UploadFile] = File(...),
    series_id: str = Form("uploaded"),
):
    """
    Upload DICOM files via multipart form. Saves to a temp directory and loads the volume.
    Supports drag-and-drop from the browser.
    """
    series_dir = os.path.join(UPLOAD_DIR, series_id)
    os.makedirs(series_dir, exist_ok=True)

    saved_count = 0
    for f in files:
        # Preserve subdirectory structure if present (for folder uploads)
        filename = f.filename or f"file_{saved_count}"
        # Flatten any path separators — save all files in a single directory
        safe_name = filename.replace("/", "_").replace("\\", "_")
        filepath = os.path.join(series_dir, safe_name)
        content = await f.read()
        with open(filepath, "wb") as out:
            out.write(content)
        saved_count += 1

    logger.info(f"Uploaded {saved_count} files for series '{series_id}' to {series_dir}")

    # Unload previous version if exists
    volume_manager.unload_volume(series_id)

    try:
        info = volume_manager.load_dicom_directory(series_id, series_dir)
        logger.info(f"Loaded uploaded volume '{series_id}': {info['dimensions']} voxels")
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load DICOM: {str(e)}")


@app.post("/volumes/load")
async def load_volume(series_id: str, dicom_dir: str):
    """Load a DICOM series from a directory on the server filesystem."""
    if not os.path.isdir(dicom_dir):
        raise HTTPException(status_code=404, detail=f"Directory not found: {dicom_dir}")

    try:
        info = volume_manager.load_dicom_directory(series_id, dicom_dir)
        logger.info(f"Loaded volume '{series_id}': {info['dimensions']} voxels")
        return info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/volumes/load-test")
async def load_test_volume(
    series_id: str = "test",
    size_x: int = 256,
    size_y: int = 256,
    size_z: int = 3000,
):
    """
    Load a synthetic test volume (gradient pattern).
    Useful for testing with >2048 slices without needing real DICOM data.
    """
    import numpy as np

    logger.info(f"Generating test volume {size_x}x{size_y}x{size_z}...")
    # Create a gradient volume with some structure
    z = np.linspace(-1000, 1000, size_z, dtype=np.int16)
    y = np.linspace(-500, 500, size_y, dtype=np.int16)
    x = np.linspace(-500, 500, size_x, dtype=np.int16)

    # 3D gradient with spherical structures
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    volume = (zz // 4).astype(np.int16)

    # Add some spheres for visual reference
    for cz in range(0, size_z, size_z // 5):
        cy, cx = size_y // 2, size_x // 2
        r2 = ((np.arange(size_z) - cz) ** 2)[:, None, None] + \
             ((np.arange(size_y) - cy) ** 2)[None, :, None] + \
             ((np.arange(size_x) - cx) ** 2)[None, None, :]
        radius = min(size_x, size_y) // 6
        mask = r2 < radius ** 2
        volume[mask] = 300

    info = volume_manager.load_from_numpy(
        series_id, volume, spacing=(1.0, 1.0, 0.5), origin=(0.0, 0.0, 0.0)
    )
    logger.info(f"Test volume '{series_id}' loaded: {info['dimensions']}")
    return info


@app.delete("/volumes/{series_id}")
async def unload_volume(series_id: str):
    """Unload a volume from memory."""
    if volume_manager.unload_volume(series_id):
        return {"status": "unloaded", "series_id": series_id}
    raise HTTPException(status_code=404, detail=f"Volume '{series_id}' not found")


@app.get("/volumes")
async def list_volumes():
    """List all loaded volumes."""
    volumes = []
    for sid in volume_manager.list_volumes():
        info = volume_manager.get_volume_info(sid)
        volumes.append(info)
    return {"volumes": volumes}


@app.get("/volumes/{series_id}")
async def get_volume_info(series_id: str):
    """Get info about a specific loaded volume."""
    info = volume_manager.get_volume_info(series_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Volume '{series_id}' not found")
    return info


@app.get("/volumes/{series_id}/slice")
async def get_slice(
    series_id: str,
    orientation: str = Query("axial", regex="^(axial|coronal|sagittal)$"),
    index: int = Query(0, ge=0),
    wc: float = Query(40.0, description="Window Center"),
    ww: float = Query(400.0, description="Window Width"),
    quality: int = Query(85, ge=1, le=100),
):
    """Get a single MPR slice as a JPEG image (REST fallback)."""
    try:
        jpeg_bytes = volume_manager.get_mpr_slice(
            series_id, orientation, index, wc, ww, quality=quality
        )
        return Response(content=jpeg_bytes, media_type="image/jpeg")
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Volume '{series_id}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# WebSocket Endpoint — Real-time MPR streaming
# ──────────────────────────────────────────────

@app.websocket("/ws/mpr/{series_id}")
async def websocket_mpr(websocket: WebSocket, series_id: str):
    """
    WebSocket endpoint for real-time MPR slice streaming.

    Client sends JSON messages:
    {
        "action": "get_slice",
        "orientation": "axial" | "coronal" | "sagittal",
        "index": 150,
        "window_center": 40,
        "window_width": 400,
        "quality": 85,
        "request_id": "optional-client-id"
    }

    Or for oblique slices:
    {
        "action": "get_oblique_slice",
        "axes": [[1,0,0],[0,1,0],[0,0,1]],
        "center": [100, 100, 50],
        "window_center": 40,
        "window_width": 400,
        "quality": 85,
        "request_id": "optional-client-id"
    }

    Server responds with binary JPEG frames prefixed with a JSON header.
    Format: [4 bytes header length][JSON header][JPEG bytes]
    """
    await websocket.accept()
    logger.info(f"WebSocket connected for series '{series_id}'")

    info = volume_manager.get_volume_info(series_id)
    if info is None:
        await websocket.send_json({
            "type": "error",
            "message": f"Volume '{series_id}' not loaded. Load it first via POST /volumes/load"
        })
        await websocket.close()
        return

    # Send volume info on connect
    await websocket.send_json({"type": "volume_info", **info})

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            action = msg.get("action", "get_slice")
            request_id = msg.get("request_id", "")

            t0 = time.perf_counter()

            try:
                if action == "get_slice":
                    jpeg_bytes = volume_manager.get_mpr_slice(
                        series_id=series_id,
                        orientation=msg.get("orientation", "axial"),
                        slice_index=msg.get("index", 0),
                        window_center=msg.get("window_center", 40.0),
                        window_width=msg.get("window_width", 400.0),
                        quality=msg.get("quality", 85),
                    )
                elif action == "get_oblique_slice":
                    jpeg_bytes = volume_manager.get_oblique_slice(
                        series_id=series_id,
                        axes_matrix=msg["axes"],
                        center=msg["center"],
                        window_center=msg.get("window_center", 40.0),
                        window_width=msg.get("window_width", 400.0),
                        quality=msg.get("quality", 85),
                    )
                else:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Unknown action: {action}",
                        "request_id": request_id,
                    })
                    continue

                elapsed_ms = (time.perf_counter() - t0) * 1000

                # Send header + binary frame
                header = json.dumps({
                    "type": "frame",
                    "request_id": request_id,
                    "orientation": msg.get("orientation", "oblique"),
                    "index": msg.get("index", -1),
                    "render_time_ms": round(elapsed_ms, 2),
                    "size_bytes": len(jpeg_bytes),
                }).encode("utf-8")

                # Protocol: [4-byte header length (big-endian)][header JSON][JPEG data]
                header_len = len(header).to_bytes(4, byteorder="big")
                await websocket.send_bytes(header_len + header + jpeg_bytes)

            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                    "request_id": request_id,
                })

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for series '{series_id}'")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


# ──────────────────────────────────────────────
# WebSocket Endpoint — Scroll streaming mode
# ──────────────────────────────────────────────

@app.websocket("/ws/mpr-stream/{series_id}")
async def websocket_mpr_stream(websocket: WebSocket, series_id: str):
    """
    Optimized WebSocket for continuous scroll streaming.

    Handles rapid scroll events by only rendering the latest requested slice,
    dropping intermediate requests to maintain responsiveness.

    Client sends:
    {
        "orientation": "axial",
        "index": 150,
        "window_center": 40,
        "window_width": 400,
        "quality": 75
    }

    Server responds with binary JPEG frames (same protocol as /ws/mpr).
    """
    await websocket.accept()
    logger.info(f"Stream WebSocket connected for series '{series_id}'")

    info = volume_manager.get_volume_info(series_id)
    if info is None:
        await websocket.send_json({
            "type": "error",
            "message": f"Volume '{series_id}' not loaded"
        })
        await websocket.close()
        return

    await websocket.send_json({"type": "volume_info", **info})

    # Latest request tracking — allows skipping stale requests during fast scroll
    latest_request: dict | None = None
    request_lock = asyncio.Lock()
    new_request_event = asyncio.Event()

    async def receiver():
        """Receives scroll events and updates latest_request."""
        nonlocal latest_request
        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                async with request_lock:
                    latest_request = msg
                new_request_event.set()
        except WebSocketDisconnect:
            new_request_event.set()  # Unblock renderer
            raise

    async def renderer():
        """Renders the latest requested slice, skipping stale ones."""
        nonlocal latest_request
        while True:
            await new_request_event.wait()
            new_request_event.clear()

            async with request_lock:
                req = latest_request
                latest_request = None

            if req is None:
                continue

            t0 = time.perf_counter()
            try:
                jpeg_bytes = volume_manager.get_mpr_slice(
                    series_id=series_id,
                    orientation=req.get("orientation", "axial"),
                    slice_index=req.get("index", 0),
                    window_center=req.get("window_center", 40.0),
                    window_width=req.get("window_width", 400.0),
                    quality=req.get("quality", 75),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000

                header = json.dumps({
                    "type": "frame",
                    "orientation": req.get("orientation", "axial"),
                    "index": req.get("index", 0),
                    "render_time_ms": round(elapsed_ms, 2),
                    "size_bytes": len(jpeg_bytes),
                }).encode("utf-8")

                header_len = len(header).to_bytes(4, byteorder="big")
                await websocket.send_bytes(header_len + header + jpeg_bytes)

            except Exception as e:
                await websocket.send_json({"type": "error", "message": str(e)})

    try:
        await asyncio.gather(receiver(), renderer())
    except WebSocketDisconnect:
        logger.info(f"Stream WebSocket disconnected for series '{series_id}'")
    except Exception as e:
        logger.error(f"Stream WebSocket error: {e}")
