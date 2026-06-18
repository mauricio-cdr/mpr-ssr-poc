# MPR Server-Side Rendering POC

Renders MPR slices server-side using VTK and streams them to the client via WebSocket.
Designed to handle volumes with >2048 slices without WebGL limitations.

## Requirements

- Python 3.10+

## Setup

```bash
cd mpr-ssr-poc
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the server

```bash
python run.py
```

The server starts at `http://localhost:4000`.

## Open the test client

Open `test_client.html` directly in your browser:

```bash
open test_client.html        # macOS
xdg-open test_client.html    # Linux
```

Or navigate manually to:
```
file:///full/path/to/mpr-ssr-poc/test_client.html
```

> The client connects to the server at `localhost:4000`. Make sure the server is running before opening the client.

## Loading DICOM images

There are three ways to load a volume:

### 1. Server-side directory

Place your DICOM files (`.dcm` or extensionless) inside `dicom_data/`:

```
mpr-ssr-poc/
  dicom_data/
    my_study/              <-- create a folder with your DICOMs here
      slice_001.dcm
      slice_002.dcm
      ...
```

Then in the client click **"Server Path"** and enter the path, e.g.:
```
./dicom_data/my_study
```

### 2. Upload from the browser

In the client you can:
- **Drag & drop** a folder with DICOMs onto the drop area
- Click **"Select Folder"** to pick a folder
- Click **"Select Files"** to pick individual files

Uploaded files are stored on the server under `dicom_data/`.

### 3. Synthetic test volume

Click **"Test Volume (3000 slices)"** to generate a synthetic 256x256x3000 volume without needing any DICOM files.

## Viewer controls

- **Sliders** below each viewport to navigate through slices
- **Mouse wheel** over a viewport to scroll
- **Window Center / Width** in the side panel to adjust brightness/contrast
- **Quality** to adjust JPEG compression (30-100)

## API

### REST

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/volumes/upload` | Upload DICOM files (multipart) |
| POST | `/volumes/load?series_id=X&dicom_dir=/path` | Load DICOM from a server directory |
| POST | `/volumes/load-test?series_id=test&size_z=3000` | Generate synthetic volume |
| GET | `/volumes` | List loaded volumes |
| GET | `/volumes/{id}` | Volume info |
| GET | `/volumes/{id}/slice?orientation=axial&index=100&wc=40&ww=400` | Single slice (JPEG) |

Interactive docs at: `http://localhost:4000/docs`

### WebSocket

**`/ws/mpr/{series_id}`** — Request-response (one slice per request)

**`/ws/mpr-stream/{series_id}`** — Optimized for continuous scrolling (drops stale requests)

#### Message protocol

Client sends JSON:
```json
{
    "orientation": "axial",
    "index": 150,
    "window_center": 40,
    "window_width": 400,
    "quality": 85
}
```

Server responds in binary:
```
[4 bytes: header length (big-endian)][JSON header][JPEG data]
```

Header JSON:
```json
{
    "type": "frame",
    "orientation": "axial",
    "index": 150,
    "render_time_ms": 12.5,
    "size_bytes": 45230
}
```

## Architecture

```
Browser (test_client.html)
    |
    | WebSocket
    |
    v
FastAPI Server (port 4000)
    |
    |-- VolumeManager
    |   |-- load_dicom_directory() -> vtkDICOMImageReader
    |   |-- load_from_numpy()     -> synthetic volume
    |   |-- get_mpr_slice()       -> vtkImageReslice -> JPEG
    |   +-- get_oblique_slice()   -> reslice with custom matrix -> JPEG
    |
    +-- WebSocket handlers
        |-- /ws/mpr/{id}        -> request-response
        +-- /ws/mpr-stream/{id} -> scroll-optimized (drop stale requests)
```
