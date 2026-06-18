"""
Volume Manager — loads DICOM series into VTK volumes and provides MPR slice extraction.
Uses pydicom for reading (supports JPEG Lossless and other transfer syntaxes)
and VTK for reslicing/MPR.
"""

import os
import io
import logging
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from PIL import Image
import pydicom

logger = logging.getLogger("mpr-ssr")


class VolumeManager:
    """Manages loaded DICOM volumes and extracts MPR slices from them."""

    def __init__(self):
        self._volumes: dict[str, dict] = {}

    def load_dicom_directory(self, series_id: str, dicom_dir: str) -> dict:
        """Load a DICOM series from a directory using pydicom (handles all transfer syntaxes)."""
        if series_id in self._volumes:
            return self._get_volume_info(series_id)

        # Read all DICOM files
        dicom_files = []
        for fname in os.listdir(dicom_dir):
            fpath = os.path.join(dicom_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                ds = pydicom.dcmread(fpath, stop_before_pixels=True)
                # Must have pixel data and position info
                if hasattr(ds, "PixelData") or "PixelData" in ds or hasattr(ds, "Rows"):
                    pos = getattr(ds, "ImagePositionPatient", None)
                    slice_loc = float(pos[2]) if pos else 0.0
                    dicom_files.append((fpath, slice_loc, ds))
            except Exception:
                continue

        if not dicom_files:
            raise ValueError(f"No valid DICOM files found in {dicom_dir}")

        # Sort by slice location
        dicom_files.sort(key=lambda x: x[1])
        logger.info(f"Found {len(dicom_files)} DICOM slices in {dicom_dir}")

        # Read metadata from first slice
        first_ds = dicom_files[0][2]
        rows = int(first_ds.Rows)
        cols = int(first_ds.Columns)
        num_slices = len(dicom_files)

        pixel_spacing = getattr(first_ds, "PixelSpacing", [1.0, 1.0])
        sp_row, sp_col = float(pixel_spacing[0]), float(pixel_spacing[1])

        # Calculate slice spacing from positions
        if num_slices > 1:
            sp_slice = abs(dicom_files[1][1] - dicom_files[0][1])
            if sp_slice == 0:
                sp_slice = float(getattr(first_ds, "SliceThickness", 1.0))
        else:
            sp_slice = float(getattr(first_ds, "SliceThickness", 1.0))

        spacing = (sp_col, sp_row, sp_slice)

        pos = getattr(first_ds, "ImagePositionPatient", [0.0, 0.0, 0.0])
        origin = (float(pos[0]), float(pos[1]), float(pos[2]))

        rescale_slope = float(getattr(first_ds, "RescaleSlope", 1.0))
        rescale_intercept = float(getattr(first_ds, "RescaleIntercept", 0.0))

        # Default window from DICOM
        default_wc = getattr(first_ds, "WindowCenter", None)
        default_ww = getattr(first_ds, "WindowWidth", None)
        if default_wc is not None:
            default_wc = float(default_wc[0]) if isinstance(default_wc, pydicom.multival.MultiValue) else float(default_wc)
        if default_ww is not None:
            default_ww = float(default_ww[0]) if isinstance(default_ww, pydicom.multival.MultiValue) else float(default_ww)

        # Build 3D numpy array
        volume_array = np.zeros((num_slices, rows, cols), dtype=np.int16)

        for i, (fpath, _, _) in enumerate(dicom_files):
            ds = pydicom.dcmread(fpath)
            px = ds.pixel_array.astype(np.float64)
            # Apply rescale
            px = px * rescale_slope + rescale_intercept
            volume_array[i] = px.astype(np.int16)

            if (i + 1) % 100 == 0:
                logger.info(f"  Loading slice {i + 1}/{num_slices}...")

        logger.info(f"Volume built: {cols}x{rows}x{num_slices}, range [{volume_array.min()}, {volume_array.max()}]")

        # Convert to VTK image data
        image_data = vtk.vtkImageData()
        image_data.SetDimensions(cols, rows, num_slices)
        image_data.SetSpacing(spacing)
        image_data.SetOrigin(origin)
        image_data.AllocateScalars(vtk.VTK_SHORT, 1)

        vtk_array = numpy_to_vtk(volume_array.ravel(), deep=True, array_type=vtk.VTK_SHORT)
        image_data.GetPointData().SetScalars(vtk_array)

        self._volumes[series_id] = {
            "image_data": image_data,
            "dimensions": (cols, rows, num_slices),
            "spacing": spacing,
            "origin": origin,
            "dicom_dir": dicom_dir,
            "default_wc": default_wc,
            "default_ww": default_ww,
        }

        return self._get_volume_info(series_id)

    def load_from_numpy(self, series_id: str, array: np.ndarray,
                        spacing: tuple = (1.0, 1.0, 1.0),
                        origin: tuple = (0.0, 0.0, 0.0)) -> dict:
        """Load a volume from a numpy array (for testing without DICOM files)."""
        if series_id in self._volumes:
            return self._get_volume_info(series_id)

        image_data = vtk.vtkImageData()
        image_data.SetDimensions(array.shape[2], array.shape[1], array.shape[0])
        image_data.SetSpacing(spacing)
        image_data.SetOrigin(origin)
        image_data.AllocateScalars(vtk.VTK_SHORT, 1)

        vtk_arr = numpy_to_vtk(array.ravel(), deep=True, array_type=vtk.VTK_SHORT)
        image_data.GetPointData().SetScalars(vtk_arr)

        dims = image_data.GetDimensions()

        self._volumes[series_id] = {
            "image_data": image_data,
            "dimensions": dims,
            "spacing": spacing,
            "origin": origin,
            "dicom_dir": None,
            "default_wc": None,
            "default_ww": None,
        }

        return self._get_volume_info(series_id)

    def get_mpr_slice(
        self,
        series_id: str,
        orientation: str,
        slice_index: int,
        window_center: float = 40.0,
        window_width: float = 400.0,
        output_size: tuple[int, int] | None = None,
        quality: int = 85,
    ) -> bytes:
        """Extract an MPR slice from a loaded volume and return it as JPEG bytes."""
        if series_id not in self._volumes:
            raise KeyError(f"Volume '{series_id}' not loaded")

        vol = self._volumes[series_id]
        image_data = vol["image_data"]
        dims = vol["dimensions"]

        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(image_data)
        reslice.SetOutputDimensionality(2)
        reslice.SetInterpolationModeToLinear()

        axes = vtk.vtkMatrix4x4()
        axes.Identity()

        spacing = vol["spacing"]
        origin = vol["origin"]

        # min spacing for isotropic output
        min_sp = min(spacing)

        if orientation == "axial":
            # XY plane, slice along Z
            max_slices = dims[2]
            slice_index = max(0, min(slice_index, max_slices - 1))
            # Identity axes (default)
            reslice.SetResliceAxes(axes)
            reslice.SetResliceAxesOrigin(origin[0], origin[1], origin[2] + slice_index * spacing[2])
            reslice.SetOutputSpacing(min_sp, min_sp, 1.0)

        elif orientation == "coronal":
            # XZ plane, slice along Y
            # Col 0 = X(1,0,0), Col 1 = Z(0,0,1), Col 2(normal) = Y(0,1,0)
            max_slices = dims[1]
            slice_index = max(0, min(slice_index, max_slices - 1))
            axes.SetElement(0, 0, 1); axes.SetElement(0, 1, 0); axes.SetElement(0, 2, 0)
            axes.SetElement(1, 0, 0); axes.SetElement(1, 1, 0); axes.SetElement(1, 2, 1)
            axes.SetElement(2, 0, 0); axes.SetElement(2, 1, 1); axes.SetElement(2, 2, 0)
            reslice.SetResliceAxes(axes)
            reslice.SetResliceAxesOrigin(origin[0], origin[1] + slice_index * spacing[1], origin[2])
            reslice.SetOutputSpacing(min_sp, min_sp, 1.0)

        elif orientation == "sagittal":
            # YZ plane, slice along X
            # Col 0 = Y(0,1,0), Col 1 = Z(0,0,1), Col 2(normal) = X(1,0,0)
            max_slices = dims[0]
            slice_index = max(0, min(slice_index, max_slices - 1))
            axes.SetElement(0, 0, 0); axes.SetElement(0, 1, 0); axes.SetElement(0, 2, 1)
            axes.SetElement(1, 0, 1); axes.SetElement(1, 1, 0); axes.SetElement(1, 2, 0)
            axes.SetElement(2, 0, 0); axes.SetElement(2, 1, 1); axes.SetElement(2, 2, 0)
            reslice.SetResliceAxes(axes)
            reslice.SetResliceAxesOrigin(origin[0] + slice_index * spacing[0], origin[1], origin[2])
            reslice.SetOutputSpacing(min_sp, min_sp, 1.0)
        else:
            raise ValueError(f"Unknown orientation: {orientation}")

        reslice.Update()
        slice_data = reslice.GetOutput()

        return self._vtk_image_to_jpeg(slice_data, window_center, window_width, output_size, quality)

    def get_oblique_slice(
        self,
        series_id: str,
        axes_matrix: list[list[float]],
        center: list[float],
        window_center: float = 40.0,
        window_width: float = 400.0,
        output_size: tuple[int, int] | None = None,
        quality: int = 85,
    ) -> bytes:
        """Extract an oblique MPR slice using a custom 3x3 rotation matrix and center point."""
        if series_id not in self._volumes:
            raise KeyError(f"Volume '{series_id}' not loaded")

        vol = self._volumes[series_id]
        image_data = vol["image_data"]

        reslice = vtk.vtkImageReslice()
        reslice.SetInputData(image_data)
        reslice.SetOutputDimensionality(2)
        reslice.SetInterpolationModeToLinear()

        axes = vtk.vtkMatrix4x4()
        axes.Identity()
        for i in range(3):
            for j in range(3):
                axes.SetElement(i, j, axes_matrix[i][j])

        reslice.SetResliceAxes(axes)
        reslice.SetResliceAxesOrigin(*center)
        reslice.Update()

        slice_data = reslice.GetOutput()
        return self._vtk_image_to_jpeg(slice_data, window_center, window_width, output_size, quality)

    def _vtk_image_to_jpeg(
        self,
        vtk_image: vtk.vtkImageData,
        window_center: float,
        window_width: float,
        output_size: tuple[int, int] | None,
        quality: int,
    ) -> bytes:
        """Convert a VTK 2D image to JPEG bytes with windowing applied."""
        dims = vtk_image.GetDimensions()
        width, height = dims[0], dims[1]

        scalars = vtk_image.GetPointData().GetScalars()
        if scalars is None:
            raise ValueError("No scalar data in slice")

        np_array = vtk_to_numpy(scalars)
        np_array = np_array.reshape(height, width).astype(np.float64)

        # Apply DICOM windowing (linear mapping)
        lower = window_center - window_width / 2.0
        upper = window_center + window_width / 2.0
        np_array = np.clip((np_array - lower) / (upper - lower) * 255.0, 0, 255)
        np_array = np_array.astype(np.uint8)

        # Flip vertically (VTK has origin at bottom-left, images at top-left)
        np_array = np.flipud(np_array)

        img = Image.fromarray(np_array, mode="L")

        if output_size:
            img = img.resize(output_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()

    def get_volume_info(self, series_id: str) -> dict | None:
        if series_id not in self._volumes:
            return None
        return self._get_volume_info(series_id)

    def _get_volume_info(self, series_id: str) -> dict:
        vol = self._volumes[series_id]
        return {
            "series_id": series_id,
            "dimensions": list(vol["dimensions"]),
            "spacing": list(vol["spacing"]),
            "origin": list(vol["origin"]),
            "total_slices": {
                "axial": vol["dimensions"][2],
                "coronal": vol["dimensions"][1],
                "sagittal": vol["dimensions"][0],
            },
            "default_window": {
                "center": vol.get("default_wc"),
                "width": vol.get("default_ww"),
            },
        }

    def list_volumes(self) -> list[str]:
        return list(self._volumes.keys())

    def unload_volume(self, series_id: str) -> bool:
        if series_id in self._volumes:
            del self._volumes[series_id]
            return True
        return False
