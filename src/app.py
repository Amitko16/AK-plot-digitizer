"""
NE111 Term Project: Plot Digitizer (Streamlit web app)

Extracts x-y data from an image of a graph when the raw data isn't available.
Everything is on one page: the upload box, then the plot, then all options:

  * Upload             png, jpg, gif and tiff; colour or greyscale
  * Axes               names for the x and y values; linear or logarithmic axes
                       (including semi-log), calibrated by clicking the origin, a
                       point on the x-axis and a point on the y-axis
  * Rotated scans      handled automatically; the view can also be straightened
  * Datasets           several named datasets, each in its own colour; click to
                       add points, undo points, delete datasets
  * CSV download       the data in the required CSV layout

Bonus features:
  * Zoom (with panning and an overview map) for precise clicking.
  * Live table of the clicked points; editing it moves the marks on the image.

Run locally:
    streamlit run src/app.py

Dependencies are listed in requirements.txt (used by Streamlit Community Cloud).
"""

import csv
import hashlib
import html
import io
import math
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Click-on-image component. It's a separate package, so it must be listed in
# requirements.txt for Streamlit Community Cloud to install it. If it's missing,
# the app still runs and explains how to fix it instead of crashing.
try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ModuleNotFoundError:
    streamlit_image_coordinates = None


# =============================================================================
# Settings
# =============================================================================

# File extensions the upload dialogue accepts ("jpeg" and "tif" are common
# alternative spellings of "jpg" and "tiff").
ACCEPTED_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff"]

# Greyscale modes with more than 8 bits per pixel (16-bit scanner TIFFs,
# 32-bit integer or floating-point TIFFs). They need rescaling to 0-255.
HIGH_BIT_DEPTH_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N", "F"}

# Each new dataset takes the first colour not already in use.
DATASET_COLORS = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#ff7f0e",  # orange
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#17becf",  # cyan
    "#bcbd22",  # olive
]
CALIBRATION_COLOR = "#ff00ff"  # magenta, not used by any dataset
GRID_COLOR = (0, 150, 255)
ZOOM_BOX_COLOR = "#ff00ff"

# The three clicks that calibrate the axes: (name shown to the user, storage key)
CALIBRATION_POINTS = [
    ("Origin", "origin"),
    ("X-axis point", "x_axis"),
    ("Y-axis point", "y_axis"),
]
CALIBRATION_LETTERS = {"origin": "O", "x_axis": "X", "y_axis": "Y"}

# What a click on the plot does: place one of the calibration points, or add a data point.
CLICK_MODE_LABELS = {
    "origin": "Place the origin",
    "x_axis": "Place the X-axis point",
    "y_axis": "Place the Y-axis point",
    "data": "Add data points",
}
CLICK_MODES = list(CLICK_MODE_LABELS.values())

MAX_DISPLAY_WIDTH = 1000          # px; bigger images are shrunk on screen, clicks scaled back
MINIMAP_WIDTH = 320               # px; overview map shown while zoomed in
MARKER_RADIUS = 5                 # px on screen
JPEG_QUALITY = 90                 # image sent to the browser: ~10x smaller than PNG for scans
MAX_ROTATION = 45.0               # degrees either way on the straightening slider
ZOOM_LEVELS = [1, 1.5, 2, 3, 4, 6, 8]
SIG_FIGS = 6                      # significant figures in tables and the CSV file

# Widgets whose values must be kept while the options are hidden (no image uploaded).
PERSISTENT_WIDGET_KEYS = [
    "x_label", "y_label",
    "x_scale", "y_scale",
    "x0_value", "x1_value", "y0_value", "y1_value",
    "click_mode",
    "rotation_angle", "show_grid",
    "active_dataset",
    "zoom",
    "sort_by_x",
]

# Settings that belong to one image; cleared when a different image is uploaded.
KEYS_TO_RESET_ON_NEW_IMAGE = [
    "calibration_points",
    "datasets",
    "active_dataset",
    "click_mode",
    "rotation_angle",
    "zoom",
    "zoom_center",
]
IMAGE_KEYS = ["image", "image_info", "image_hash", "image_name", "image_file_id"]

MISSING_PACKAGE_MESSAGE = (
    "Clicking on the image needs the package **streamlit-image-coordinates**, "
    "which isn't installed on this server. In your GitHub repo, make sure "
    "`requirements.txt` (at the top of the repo) contains `streamlit-image-coordinates`, then reinstall it. "
    "On Streamlit Community Cloud, open **Manage app → ⋮ → Reboot app**."
)

HOW_TO = """
1. **Upload** a picture of your graph. It appears as the plot, with all options below it.
2. Under **Axes & calibration**, name the axes, choose linear or logarithmic for each, and
   type the values of two labelled ticks (one on each axis) and of the origin.
3. **Click the plot** on the origin, then the x-axis tick, then the y-axis tick. The
   "Clicking the plot will" choice under the plot moves through them for you.
4. **Click along a line** to add its points. Use **Add dataset** for each extra line.
5. Zoom in for precise clicks, straighten a tilted scan if you like (values are correct
   either way), and fix points in the table: editing it moves the points on the plot.
6. **Download the CSV** at the bottom of the page.
"""


# =============================================================================
# Loading the uploaded image
# =============================================================================

def _stretch_to_8bit(img):
    """Rescale a 16-bit, 32-bit or float greyscale image to 8-bit (0-255)."""
    arr = np.asarray(img, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0)
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo) * 255.0
    else:
        arr = np.zeros_like(arr)
    return Image.fromarray(np.round(arr).astype(np.uint8), mode="L")


def _flatten_onto_white(img):
    """Place a transparent image on a white background (like paper)."""
    img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, img).convert("RGB")


def load_image(file_bytes):
    """
    Open the bytes of an uploaded image and return (rgb_image, info).

    Whatever comes in (colour, greyscale, black-and-white, palette GIF,
    16-bit TIFF, CMYK JPG, transparent PNG), the returned image is always
    8-bit RGB, so the rest of the app only handles one format. Greyscale
    images still look grey; they're stored with three identical channels so
    coloured markers can be drawn on top.
    """
    img = Image.open(io.BytesIO(file_bytes))
    file_format = img.format            # "PNG", "JPEG", "GIF" or "TIFF"
    original_mode = img.mode            # e.g. "RGB", "L", "P", "I;16", "1"
    n_frames = getattr(img, "n_frames", 1)

    # Animated GIFs and multi-page TIFFs: use the first frame / page.
    if n_frames > 1:
        img.seek(0)

    # Phone photos are often saved sideways with an EXIF flag saying how to
    # rotate them. Apply that rotation now.
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        img = img.copy()

    if img.mode in HIGH_BIT_DEPTH_MODES:
        img = _stretch_to_8bit(img)

    has_transparency = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    if img.mode == "P" or has_transparency:
        # "P" = palette image (most GIFs). Expanding through RGBA keeps any
        # transparent colour, which is then filled with white.
        img = _flatten_onto_white(img)
    else:
        # Handles "1" (black and white), "L" (greyscale), "CMYK", "YCbCr", "RGB".
        img = img.convert("RGB")

    # Greyscale check: every pixel has R == G == B (also catches greyscale
    # scans saved as colour files).
    arr = np.asarray(img)
    is_greyscale = bool(
        np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])
    )

    info = {
        "format": file_format,
        "original_mode": original_mode,
        "width": img.width,
        "height": img.height,
        "n_frames": n_frames,
        "is_greyscale": is_greyscale,
    }
    return img, info


def get_display_image():
    """
    Screen-sized copy of the uploaded image, made once per upload. Showing or
    rotating this small copy is far faster than using a full-resolution scan.
    """
    key = st.session_state.get("image_hash")
    cached = st.session_state.get("_display_image")
    if cached is None or cached[0] != key:
        img = st.session_state["image"]
        scale = min(1.0, MAX_DISPLAY_WIDTH / img.width)
        if scale < 1:
            size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
            img = img.resize(size, Image.LANCZOS, reducing_gap=2.0)
        cached = (key, img)
        st.session_state["_display_image"] = cached
    return cached[1]


def _reduced_image(factor):
    """Full-size image shrunk by 2, 4 or 8 (box average), made once per upload and size."""
    if factor == 1:
        return st.session_state["image"]
    key = st.session_state.get("image_hash")
    cached = st.session_state.get("_reduced_images")
    if cached is None or cached[0] != key:
        cached = (key, {})
        st.session_state["_reduced_images"] = cached
    if factor not in cached[1]:
        cached[1][factor] = st.session_state["image"].reduce(factor)
    return cached[1][factor]


def clear_image():
    """Forget the image and everything placed on it."""
    for key in IMAGE_KEYS + KEYS_TO_RESET_ON_NEW_IMAGE:
        st.session_state.pop(key, None)


def image_upload_section():
    """
    Draw the upload dialogue and return the uploaded image (PIL, RGB) or None.
    The decoded image is kept in st.session_state["image"] so it is only
    decoded once per upload.
    """
    uploaded = st.file_uploader(
        "Upload an image of your graph",
        type=ACCEPTED_TYPES,
        help="PNG, JPG, GIF or TIFF. Colour and greyscale images both work.",
    )

    if uploaded is None:
        # The user removed the file with the ✕ button (or hasn't uploaded one yet).
        if "image" in st.session_state:
            clear_image()
        return None

    # Streamlit gives each upload an id, so the file is only read and hashed once.
    file_id = getattr(uploaded, "file_id", None)
    if file_id is None or file_id != st.session_state.get("image_file_id"):
        file_bytes = uploaded.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        st.session_state["image_file_id"] = file_id

        # Decode only when the content differs (re-uploading the same file keeps your work).
        if st.session_state.get("image_hash") != file_hash:
            try:
                img, info = load_image(file_bytes)
            except Image.DecompressionBombError:
                st.session_state.pop("image_file_id", None)  # show the error again on rerun
                st.error("This image is too large to open safely. Try a smaller scan.")
                return None
            except Exception as err:
                st.session_state.pop("image_file_id", None)
                st.error(
                    f"Could not open **{uploaded.name}** as an image. "
                    f"Make sure it is a valid PNG, JPG, GIF or TIFF file.\n\n({err})"
                )
                return None

            st.session_state["image"] = img
            st.session_state["image_info"] = info
            st.session_state["image_hash"] = file_hash
            st.session_state["image_name"] = uploaded.name

            # Points clicked on a previous image don't apply to this one. The plot
            # is drawn later in this same run, so put the defaults back now.
            for key in KEYS_TO_RESET_ON_NEW_IMAGE:
                st.session_state.pop(key, None)
            init_state()

    if "image" not in st.session_state:
        return None

    info = st.session_state["image_info"]
    colour_label = "greyscale" if info["is_greyscale"] else "colour"
    st.caption(
        f"{info['format']}, {info['width']} × {info['height']} px, "
        f"{colour_label} (original mode: {info['original_mode']})"
    )
    if info["n_frames"] > 1:
        st.info(f"This file contains {info['n_frames']} frames/pages. Only the first one is used.")
    return st.session_state["image"]


# =============================================================================
# Session state: settings and datasets
# =============================================================================

def init_state():
    """Create default values the first time the app runs (or after a reset)."""
    defaults = {
        "x_label": "x",
        "y_label": "y",
        "x_scale": "Linear",
        "y_scale": "Linear",
        "x0_value": 0.0,
        "x1_value": 10.0,
        "y0_value": 0.0,
        "y1_value": 10.0,
        "click_mode": CLICK_MODE_LABELS["origin"],
        "rotation_angle": 0.0,
        "show_grid": False,
        "active_dataset": 0,
        "zoom": 1,
        "zoom_center": None,      # full-size image pixel at the centre of the zoomed view
        "sort_by_x": False,
        "dataset_uid": 0,
        "table_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "calibration_points" not in st.session_state:
        st.session_state["calibration_points"] = {}  # key -> (x, y) pixel in the uploaded image
    if "datasets" not in st.session_state:
        st.session_state["datasets"] = []

    # Streamlit deletes a widget's value when the widget isn't drawn (the
    # options are hidden until an image is uploaded). Re-saving each value at
    # the top of every run keeps it.
    for key in PERSISTENT_WIDGET_KEYS:
        st.session_state[key] = st.session_state[key]

    if not st.session_state["datasets"]:
        add_dataset()
    if st.session_state["active_dataset"] >= len(st.session_state["datasets"]):
        st.session_state["active_dataset"] = 0


def active_dataset():
    return st.session_state["datasets"][st.session_state["active_dataset"]]


def _points_changed():
    """Redraw the editable table from scratch after points change outside it."""
    st.session_state["table_version"] += 1


def add_dataset():
    """Append a new empty dataset with its own colour and make it the active one."""
    datasets = st.session_state["datasets"]
    st.session_state["dataset_uid"] += 1

    used_colors = {d["color"] for d in datasets}
    free_colors = [c for c in DATASET_COLORS if c not in used_colors]
    color = free_colors[0] if free_colors else DATASET_COLORS[len(datasets) % len(DATASET_COLORS)]

    existing_names = {d["name"] for d in datasets}
    number = len(datasets) + 1
    while f"Dataset {number}" in existing_names:
        number += 1

    datasets.append({
        "uid": st.session_state["dataset_uid"],  # never reused; used in widget keys
        "name": f"Dataset {number}",
        "color": color,
        "points": [],  # (x, y) pixel positions in the full-size uploaded image
    })
    st.session_state["active_dataset"] = len(datasets) - 1


def get_click_mode():
    """'origin', 'x_axis', 'y_axis' or 'data'."""
    return {label: mode for mode, label in CLICK_MODE_LABELS.items()}[st.session_state["click_mode"]]


def set_click_mode(mode):
    st.session_state["click_mode"] = CLICK_MODE_LABELS[mode]


def _on_add_dataset():
    add_dataset()
    set_click_mode("data")


def _on_choose_dataset():
    set_click_mode("data")


def _rename_dataset(uid, widget_key):
    new_name = st.session_state[widget_key].strip()
    if new_name:
        for d in st.session_state["datasets"]:
            if d["uid"] == uid:
                d["name"] = new_name


def _undo_point():
    points = active_dataset()["points"]
    if points:
        points.pop()
        _points_changed()


def _clear_points():
    active_dataset()["points"].clear()
    _points_changed()


def _delete_dataset():
    datasets = st.session_state["datasets"]
    index = st.session_state["active_dataset"]
    datasets.pop(index)
    if datasets:
        st.session_state["active_dataset"] = min(index, len(datasets) - 1)
    else:
        add_dataset()  # there is always at least one dataset to click into
    _points_changed()


def axis_names():
    """The x and y labels, with fallbacks so columns are never blank or identical."""
    x_name = st.session_state["x_label"].strip() or "x"
    y_name = st.session_state["y_label"].strip() or "y"
    if x_name == y_name:
        x_name, y_name = f"{x_name} (x)", f"{y_name} (y)"
    return x_name, y_name


# =============================================================================
# Calibration maths (linear / log axes, rotated scans)
# =============================================================================

def build_calibration(points, x_values, y_values, x_log, y_log):
    """
    Work out how to turn a pixel position into an (x, y) data value.

    points        pixel positions of "origin", "x_axis" and "y_axis"
    x_values      (x value at the origin, x value at the x-axis point)
    y_values      (y value at the origin, y value at the y-axis point)
    x_log, y_log  True if that axis is logarithmic

    Raises ValueError with a message for the user if something is wrong.

    How it works: any pixel P can be written as
        P = O + a * (X - O) + b * (Y - O)
    where O, X, Y are the three calibration clicks. 'a' is how far along the
    x-axis P is (0 at the origin, 1 at the x-axis point) and 'b' how far up the
    y-axis. The axis directions come from the clicks themselves, so a tilted
    scan is handled automatically: nothing assumes the x-axis is horizontal or
    the y-axis vertical.
    """
    missing = [name for name, key in CALIBRATION_POINTS if key not in points]
    if missing:
        raise ValueError("Still to place on the image: " + ", ".join(missing) + ".")

    (x0, x1), (y0, y1) = x_values, y_values
    if x0 == x1:
        raise ValueError("The origin and the X-axis point need different x values.")
    if y0 == y1:
        raise ValueError("The origin and the Y-axis point need different y values.")
    if x_log and (x0 <= 0 or x1 <= 0):
        raise ValueError("A logarithmic x-axis needs positive values (e.g. 1 and 100), "
                         "because the log of zero or a negative number is undefined.")
    if y_log and (y0 <= 0 or y1 <= 0):
        raise ValueError("A logarithmic y-axis needs positive values (e.g. 1 and 100), "
                         "because the log of zero or a negative number is undefined.")

    origin = np.array(points["origin"], dtype=float)
    x_dir = np.array(points["x_axis"], dtype=float) - origin
    y_dir = np.array(points["y_axis"], dtype=float) - origin
    if np.linalg.norm(x_dir) < 2 or np.linalg.norm(y_dir) < 2:
        raise ValueError("The X-axis and Y-axis points must be away from the origin.")
    cross = x_dir[0] * y_dir[1] - x_dir[1] * y_dir[0]
    sin_angle = abs(cross) / (np.linalg.norm(x_dir) * np.linalg.norm(y_dir))
    if sin_angle < 0.05:
        raise ValueError("The three calibration points are almost in a straight line. "
                         "Place the X-axis point on the x-axis and the Y-axis point on the y-axis.")

    return {
        "origin": origin,
        "x_dir": x_dir,
        "y_dir": y_dir,
        "to_ab": np.linalg.inv(np.column_stack([x_dir, y_dir])),  # pixel offset -> (a, b)
        "x": (x0, x1, x_log),
        "y": (y0, y1, y_log),
    }


def _axis_value(fraction, v0, v1, is_log):
    """Value at a fraction along an axis: 0 gives v0, 1 gives v1."""
    if is_log:
        # Evenly spaced on a log axis means evenly spaced in log10(value).
        return 10 ** (np.log10(v0) + fraction * (np.log10(v1) - np.log10(v0)))
    values = v0 + fraction * (v1 - v0)
    # Rounding noise such as -1e-16 for a point on an axis becomes a clean 0.
    return np.where(np.abs(values) < 1e-12 * (abs(v0) + abs(v1)), 0.0, values)


def _axis_fraction(value, v0, v1, is_log, axis):
    """The reverse of _axis_value: how far along the axis a value lies."""
    if is_log:
        if value <= 0:
            raise ValueError(f"{axis} must be positive on a logarithmic axis.")
        return (math.log10(value) - math.log10(v0)) / (math.log10(v1) - math.log10(v0))
    return (value - v0) / (v1 - v0)


def pixel_to_data(calibration, pixel_points):
    """Convert a list of (x, y) pixel positions to arrays of data x and y values."""
    offsets = np.asarray(pixel_points, dtype=float).reshape(-1, 2) - calibration["origin"]
    ab = offsets @ calibration["to_ab"].T
    xs = _axis_value(ab[:, 0], *calibration["x"])
    ys = _axis_value(ab[:, 1], *calibration["y"])
    return xs, ys


def data_to_pixel(calibration, x, y):
    """Convert a data value (x, y) to a pixel position: the reverse of pixel_to_data."""
    a = _axis_fraction(x, *calibration["x"], axis="x")
    b = _axis_fraction(y, *calibration["y"], axis="y")
    p = calibration["origin"] + a * calibration["x_dir"] + b * calibration["y_dir"]
    return float(p[0]), float(p[1])


def get_calibration():
    """Return (calibration, None) if ready, otherwise (None, message)."""
    ss = st.session_state
    try:
        calibration = build_calibration(
            ss["calibration_points"],
            (ss["x0_value"], ss["x1_value"]),
            (ss["y0_value"], ss["y1_value"]),
            ss["x_scale"] == "Logarithmic",
            ss["y_scale"] == "Logarithmic",
        )
        return calibration, None
    except ValueError as err:
        return None, str(err)


def _normalise_tilt(degrees):
    """Fold an angle into (-90, 90] so an axis pointing 'backwards' still gives a small tilt."""
    while degrees > 90:
        degrees -= 180
    while degrees <= -90:
        degrees += 180
    return degrees


def axis_tilts(points):
    """
    How far each axis is tilted in the uploaded image, in degrees
    (+ = counter-clockwise), and the angle between the axes (90 if square).
    """
    tilts = {}
    if "origin" not in points:
        return tilts
    ox, oy = points["origin"]
    if "x_axis" in points:
        dx, dy = points["x_axis"][0] - ox, points["x_axis"][1] - oy
        if dx or dy:
            # Image y grows downwards, hence the minus sign.
            tilts["x"] = _normalise_tilt(math.degrees(math.atan2(-dy, dx)))
    if "y_axis" in points:
        dx, dy = points["y_axis"][0] - ox, points["y_axis"][1] - oy
        if dx or dy:
            tilts["y"] = _normalise_tilt(math.degrees(math.atan2(-dx, -dy)))
    if "x" in tilts and "y" in tilts:
        u = np.subtract(points["x_axis"], points["origin"])
        v = np.subtract(points["y_axis"], points["origin"])
        cos_angle = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
        tilts["between"] = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
    return tilts


# =============================================================================
# Showing the image on screen: shrink, straighten, zoom
# =============================================================================

class ScreenView:
    """
    How the uploaded image appears on screen: the screen-sized copy, rotated
    by the straightening angle (the "base view"), then optionally magnified
    around a centre point (zoom).

    All clicks are stored as pixel positions in the full-size uploaded image.
    This class converts between those and screen positions, so straightening
    or zooming never changes points already placed.
    """

    def __init__(self, display_image, original_size, angle=0.0, zoom=1, center=None,
                 get_source=None, base_image=None):
        self.w, self.h = original_size
        self.sx = display_image.width / self.w   # full size -> display copy
        self.sy = display_image.height / self.h
        self.cx, self.cy = display_image.width / 2, display_image.height / 2
        t = math.radians(angle)
        self.cos, self.sin = math.cos(t), math.sin(t)

        if base_image is None:
            # PIL rotates counter-clockwise; expand=True keeps the corners.
            base_image = (display_image.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")
                          if angle else display_image)
        self.base_image = base_image
        self.W, self.H = base_image.size
        self.rx, self.ry = self.W / 2, self.H / 2

        # Zoom window (in base-view pixels), kept inside the image.
        self.zoom = float(zoom)
        half_w, half_h = self.W / (2 * self.zoom), self.H / (2 * self.zoom)
        bx, by = self.base_from_original(center) if center is not None else (self.rx, self.ry)
        self.zx = min(max(bx, half_w), self.W - half_w)
        self.zy = min(max(by, half_h), self.H - half_h)
        self.window = (self.zx - half_w, self.zy - half_h, self.zx + half_w, self.zy + half_h)

        self.image = base_image if self.zoom == 1 else self._render_zoomed(get_source)
        self._thumbnail = None

    # --- coordinate conversions -------------------------------------------
    def base_from_original(self, point):
        vx = point[0] * self.sx - self.cx
        vy = point[1] * self.sy - self.cy
        return (vx * self.cos + vy * self.sin + self.rx,
                -vx * self.sin + vy * self.cos + self.ry)

    def original_from_base(self, point):
        vx, vy = point[0] - self.rx, point[1] - self.ry
        return ((vx * self.cos - vy * self.sin + self.cx) / self.sx,
                (vx * self.sin + vy * self.cos + self.cy) / self.sy)

    def to_screen(self, point):
        """Full-size image pixel -> screen pixel."""
        bx, by = self.base_from_original(point)
        return ((bx - self.zx) * self.zoom + self.rx,
                (by - self.zy) * self.zoom + self.ry)

    def from_screen(self, point):
        """Screen pixel -> full-size image pixel (the reverse of to_screen)."""
        return self.original_from_base(((point[0] - self.rx) / self.zoom + self.zx,
                                        (point[1] - self.ry) / self.zoom + self.zy))

    # --- drawing ------------------------------------------------------------
    def _render_zoomed(self, get_source):
        """
        Draw the zoomed view straight from the full-size image (or a half- or
        quarter-size copy when that is still sharper than needed), so zooming
        shows real detail instead of enlarged screen pixels.
        """
        scale = self.zoom * self.sx  # screen pixels per full-size pixel
        factor = 1
        while factor < 8 and scale * factor * 2 <= 1.0:
            factor *= 2
        source = get_source(factor)

        def source_xy(q):
            px, py = self.from_screen(q)
            return px / factor, py / factor

        # One affine transform does the rotation, shrinking and zoom together.
        b = source_xy((0, 0))
        ex, ey = source_xy((1, 0)), source_xy((0, 1))
        coeffs = (ex[0] - b[0], ey[0] - b[0], b[0], ex[1] - b[1], ey[1] - b[1], b[1])
        return source.transform((self.W, self.H), Image.AFFINE, coeffs,
                                resample=Image.BICUBIC, fillcolor="white")

    def thumbnail(self):
        """Small copy of the base view for the zoom overview map."""
        if self._thumbnail is None:
            scale = min(1.0, MINIMAP_WIDTH / self.W)
            size = (max(1, round(self.W * scale)), max(1, round(self.H * scale)))
            self._thumbnail = self.base_image.resize(size, Image.LANCZOS) if scale < 1 else self.base_image
        return self._thumbnail


def get_screen_view(zoomed=True):
    """The current view (rebuilt only when the image, angle or zoom changes)."""
    ss = st.session_state
    angle = float(ss["rotation_angle"])
    base_key = (ss.get("image_hash"), angle)
    cached = ss.get("_base_view")
    if cached is None or cached[0] != base_key:
        cached = (base_key, ScreenView(get_display_image(), ss["image"].size, angle))
        ss["_base_view"] = cached
    base = cached[1]

    zoom = float(ss["zoom"]) if zoomed else 1.0
    if zoom == 1:
        return base
    key = base_key + (zoom, ss["zoom_center"])
    cached = ss.get("_zoom_view")
    if cached is None or cached[0] != key:
        view = ScreenView(get_display_image(), ss["image"].size, angle, zoom, ss["zoom_center"],
                          get_source=_reduced_image, base_image=base.base_image)
        cached = (key, view)
        ss["_zoom_view"] = cached
    return cached[1]


@lru_cache(maxsize=1)
def _label_font():
    try:
        return ImageFont.load_default(size=16)
    except Exception:
        return ImageFont.load_default()


def draw_overlay(view, show_points=True, show_calibration=True, show_grid=False):
    """Copy of the on-screen image with grid, calibration marks and data points drawn on it."""
    canvas = view.image.copy()
    draw = ImageDraw.Draw(canvas)
    r = MARKER_RADIUS

    if show_grid:
        step = 40
        for gx in range(step, canvas.width, step):
            draw.line([(gx, 0), (gx, canvas.height)], fill=GRID_COLOR, width=1)
        for gy in range(step, canvas.height, step):
            draw.line([(0, gy), (canvas.width, gy)], fill=GRID_COLOR, width=1)

    if show_calibration:
        screen = {k: view.to_screen(p) for k, p in st.session_state["calibration_points"].items()}
        if "origin" in screen:
            for k in ("x_axis", "y_axis"):
                if k in screen:
                    draw.line([screen["origin"], screen[k]], fill=CALIBRATION_COLOR, width=2)
        font = _label_font()
        for k, (x, y) in screen.items():
            draw.line([(x - 2 * r, y), (x + 2 * r, y)], fill=CALIBRATION_COLOR, width=2)
            draw.line([(x, y - 2 * r), (x, y + 2 * r)], fill=CALIBRATION_COLOR, width=2)
            draw.text((x + 2 * r + 2, y - 4 * r), CALIBRATION_LETTERS[k], fill=CALIBRATION_COLOR, font=font)

    if show_points:
        active = st.session_state["active_dataset"]
        for i, dataset in enumerate(st.session_state["datasets"]):
            rr = r + 1 if i == active else r
            for p in dataset["points"]:
                x, y = view.to_screen(p)
                draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=dataset["color"], outline="black")

    return canvas


# =============================================================================
# Clicking on the image
# =============================================================================

def clickable_image(canvas, key, on_click, cursor="crosshair"):
    """
    Show an image that reacts to clicks. on_click runs *before* the next
    rerun, so the new marker appears straight away in a single rerun.
    """
    if streamlit_image_coordinates is None:
        st.error(MISSING_PACKAGE_MESSAGE)
        st.image(canvas)
        return
    streamlit_image_coordinates(
        canvas, key=key, width="content", cursor=cursor,
        image_format="JPEG", jpeg_quality=JPEG_QUALITY, on_click=on_click,
    )


def _click_position(key, image_size):
    """Position of the latest click on the image with this key, in that image's pixels."""
    value = st.session_state.get(key)
    if not value:
        return None
    # The browser may show the image smaller than its real size.
    sx = image_size[0] / value["width"] if value.get("width") else 1.0
    sy = image_size[1] / value["height"] if value.get("height") else 1.0
    return value["x"] * sx, value["y"] * sy


def read_click(key):
    """Full-size image pixel of the click just made on the main image."""
    view = get_screen_view()
    position = _click_position(key, view.image.size)
    return None if position is None else view.from_screen(position)


def _on_plot_click():
    """A click on the plot places a calibration point or adds a data point."""
    point = read_click("plot_click")
    if point is None:
        return
    mode = get_click_mode()
    if mode == "data":
        active_dataset()["points"].append(point)
        _points_changed()
        return
    points = st.session_state["calibration_points"]
    points[mode] = point
    # Move on to the next calibration point still to place, then to data points.
    missing = [k for _, k in CALIBRATION_POINTS if k not in points]
    set_click_mode(missing[0] if missing else "data")


# --- zoom controls -------------------------------------------------------

def _pan(dx, dy):
    """Move the zoomed area by half a window (dx, dy are -1, 0 or +1)."""
    view = get_screen_view()
    x0, y0, x1, y1 = view.window
    new_center = (view.zx + dx * (x1 - x0) / 2, view.zy + dy * (y1 - y0) / 2)
    st.session_state["zoom_center"] = tuple(view.original_from_base(new_center))


def _reset_zoom():
    st.session_state["zoom"] = 1
    st.session_state["zoom_center"] = None


def _on_minimap_click():
    base = get_screen_view(zoomed=False)
    position = _click_position("zoom_map", base.thumbnail().size)
    if position is not None:
        scale = base.W / base.thumbnail().width
        st.session_state["zoom_center"] = tuple(
            base.original_from_base((position[0] * scale, position[1] * scale)))


def zoom_panel():
    """Zoom level, pan buttons and an overview map to pick the zoomed area."""
    st.select_slider("Zoom", options=ZOOM_LEVELS, key="zoom", format_func=lambda z: f"{z:g}×")
    zoomed = st.session_state["zoom"] != 1
    cols = st.columns(4)
    for col, (label, dx, dy, tip) in zip(cols, [("←", -1, 0, "Pan left"), ("→", 1, 0, "Pan right"),
                                                ("↑", 0, -1, "Pan up"), ("↓", 0, 1, "Pan down")]):
        col.button(label, on_click=_pan, args=(dx, dy), disabled=not zoomed, help=tip, width="stretch")
    st.button("Reset zoom", on_click=_reset_zoom, disabled=not zoomed, width="stretch")

    if zoomed:
        base = get_screen_view(zoomed=False)
        view = get_screen_view()
        overview = base.thumbnail().copy()
        scale = overview.width / base.W
        x0, y0, x1, y1 = (v * scale for v in view.window)
        ImageDraw.Draw(overview).rectangle([x0, y0, x1, y1], outline=ZOOM_BOX_COLOR, width=2)
        st.caption("Overview: click to move the zoomed area.")
        clickable_image(overview, key="zoom_map", on_click=_on_minimap_click, cursor="pointer")


# =============================================================================
# Editable table of points (bonus) and the CSV file
# =============================================================================

def _is_blank(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _round_sig(values, digits=SIG_FIGS):
    return [float(f"{v:.{digits}g}") for v in values]


def points_to_table(points, calibration):
    """One dataset's points as a table: data values if calibrated, otherwise pixels."""
    if not points:
        xs, ys = [], []
    elif calibration is None:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
    else:
        xs, ys = pixel_to_data(calibration, points)
    return pd.DataFrame({"x": _round_sig(xs), "y": _round_sig(ys)}, dtype=float)


def apply_table_edits(points, changes, calibration):
    """
    Apply edits made in st.data_editor to a dataset's pixel points.

    changes is the editor's state: {"edited_rows": {row: {column: value}},
    "added_rows": [{column: value}], "deleted_rows": [row]}.
    Returns (new_points, problems), where problems lists edits that couldn't be used.
    """
    if calibration is None:
        def to_values(p):
            return float(p[0]), float(p[1])

        def to_pixel(x, y):
            return float(x), float(y)
    else:
        def to_values(p):
            xs, ys = pixel_to_data(calibration, [p])
            return float(xs[0]), float(ys[0])

        def to_pixel(x, y):
            return data_to_pixel(calibration, x, y)

    new_points = list(points)
    problems = []

    for row, columns in changes.get("edited_rows", {}).items():
        r = int(row)
        if not 0 <= r < len(new_points):
            continue
        x, y = to_values(new_points[r])
        for column, value in columns.items():
            if _is_blank(value):
                problems.append(f"Row {r + 1}: a value can't be empty. Delete the row instead.")
            elif column == "x":
                x = float(value)
            elif column == "y":
                y = float(value)
        try:
            new_points[r] = to_pixel(x, y)
        except ValueError as err:
            problems.append(f"Row {r + 1}: {err}")

    for r in sorted({int(r) for r in changes.get("deleted_rows", [])}, reverse=True):
        if 0 <= r < len(new_points):
            new_points.pop(r)

    for row in changes.get("added_rows", []):
        x, y = row.get("x"), row.get("y")
        if _is_blank(x) or _is_blank(y):
            problems.append("New rows need both an x and a y value.")
            continue
        try:
            new_points.append(to_pixel(float(x), float(y)))
        except ValueError as err:
            problems.append(f"New row: {err}")

    return new_points, problems


def _on_table_edit(uid, widget_key):
    changes = st.session_state.get(widget_key) or {}
    calibration, _ = get_calibration()
    for d in st.session_state["datasets"]:
        if d["uid"] == uid:
            d["points"], problems = apply_table_edits(d["points"], changes, calibration)
            st.session_state["_table_problems"] = problems
    _points_changed()  # fresh editor showing the stored values


def points_editor(dataset, calibration):
    """Live, editable table of one dataset's points. Edits move the marks on the image."""
    x_name, y_name = axis_names() if calibration else ("pixel x", "pixel y")
    widget_key = f"points_table_{dataset['uid']}_{st.session_state['table_version']}"
    st.data_editor(
        points_to_table(dataset["points"], calibration),
        key=widget_key,
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "x": st.column_config.NumberColumn(x_name, required=True),
            "y": st.column_config.NumberColumn(y_name, required=True),
        },
        on_change=_on_table_edit,
        args=(dataset["uid"], widget_key),
    )
    for problem in st.session_state.pop("_table_problems", []):
        st.warning(problem)


def csv_rows(datasets, calibration, x_name, y_name, sort_by_x=False):
    """
    Rows of the CSV file, as required by the project:
      row 1: dataset names (each above its pair of columns)
      row 2: x and y axis names for each dataset
      then:  the x and y values of each point (blank when a dataset is shorter)
    Datasets with no points are left out.
    """
    columns = []
    for d in datasets:
        if not d["points"]:
            continue
        xs, ys = pixel_to_data(calibration, d["points"])
        if sort_by_x:
            order = np.argsort(xs, kind="stable")
            xs, ys = xs[order], ys[order]
        columns.append((d["name"], xs, ys))

    names_row, labels_row = [], []
    for name, _, _ in columns:
        names_row += [name, ""]
        labels_row += [x_name, y_name]
    rows = [names_row, labels_row]

    n_rows = max((len(xs) for _, xs, _ in columns), default=0)
    for i in range(n_rows):
        row = []
        for _, xs, ys in columns:
            row += [f"{xs[i]:.{SIG_FIGS}g}", f"{ys[i]:.{SIG_FIGS}g}"] if i < len(xs) else ["", ""]
        rows.append(row)
    return rows


def rows_to_csv(rows):
    """CSV file contents as bytes."""
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    text = buffer.getvalue()
    # Excel needs a byte-order mark to show symbols such as µ or ° correctly.
    return text.encode("utf-8-sig" if any(ord(c) > 127 for c in text) else "utf-8")


def show_csv_table(rows):
    """Show the CSV exactly as it will be laid out (dataset names in the header)."""
    keys = [f"c{i}" for i in range(len(rows[0]))]
    table = pd.DataFrame(rows[1:], columns=keys)
    config = {k: st.column_config.TextColumn(name or " ") for k, name in zip(keys, rows[0])}
    st.dataframe(table, hide_index=True, column_config=config)


# =============================================================================
# Page layout: the plot on top, all options below
# =============================================================================

def _clear_calibration():
    st.session_state["calibration_points"] = {}
    set_click_mode("origin")


def _auto_straighten():
    tilts = axis_tilts(st.session_state["calibration_points"])
    measured = [tilts[k] for k in ("x", "y") if k in tilts]
    if measured:
        angle = -sum(measured) / len(measured)  # rotate back the other way
        st.session_state["rotation_angle"] = round(max(-MAX_ROTATION, min(MAX_ROTATION, angle)), 1)


def _reset_rotation():
    st.session_state["rotation_angle"] = 0.0


def plot_section():
    """The clickable plot, with what a click does and the dataset colours right under it."""
    clickable_image(draw_overlay(get_screen_view(), show_grid=st.session_state["show_grid"]),
                    key="plot_click", on_click=_on_plot_click)

    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.radio("Clicking the plot will:", CLICK_MODES, key="click_mode", horizontal=True)
    c2.button("Undo last point", on_click=_undo_point,
              disabled=not active_dataset()["points"], width="stretch")

    placed = st.session_state["calibration_points"]
    marks = " · ".join(f"{name} {'✓' if key in placed else '–'}" for name, key in CALIBRATION_POINTS)
    st.caption(f"Calibration points: {marks} · Data points go to: **{active_dataset()['name']}**")

    calibration, error = get_calibration()
    if error:
        st.warning(error + " Set the axis values under **Axes & calibration** below.")

    legend = " &nbsp;&nbsp; ".join(
        f'<span style="color:{d["color"]}; font-size:1.3em;">&#9679;</span> '
        f'{html.escape(d["name"])} ({len(d["points"])} point{"" if len(d["points"]) == 1 else "s"})'
        for d in st.session_state["datasets"]
    )
    st.markdown(legend, unsafe_allow_html=True)


def axes_box():
    st.markdown("**Axes & calibration**")
    c1, c2 = st.columns(2)
    c1.text_input("X-axis label", key="x_label", placeholder="e.g. Time (s)")
    c2.text_input("Y-axis label", key="y_label", placeholder="e.g. Voltage (V)")
    c1.radio("X-axis scale", ["Linear", "Logarithmic"], key="x_scale", horizontal=True)
    c2.radio("Y-axis scale", ["Linear", "Logarithmic"], key="y_scale", horizontal=True)
    c1.number_input("x value at the origin", key="x0_value", format="%g")
    c2.number_input("y value at the origin", key="y0_value", format="%g")
    c1.number_input("x value at the X-axis point", key="x1_value", format="%g")
    c2.number_input("y value at the Y-axis point", key="y1_value", format="%g")
    st.caption("One logarithmic axis makes a semi-log plot. On a log axis, type the actual "
               "values (e.g. 1 and 1000), not their logarithms. Ticks far from the origin "
               "give the most accurate results.")
    st.button("Clear calibration points", on_click=_clear_calibration)


def datasets_box():
    st.markdown("**Datasets**")
    datasets = st.session_state["datasets"]
    st.selectbox(
        "Active dataset (your clicks add points to it)",
        options=list(range(len(datasets))),
        format_func=lambda i: datasets[i]["name"],
        key="active_dataset",
        on_change=_on_choose_dataset,
    )
    active = active_dataset()
    name_key = f"dataset_name_{active['uid']}"
    st.text_input("Name of the active dataset", value=active["name"], key=name_key,
                  on_change=_rename_dataset, args=(active["uid"], name_key))

    n_points = len(active["points"])
    c1, c2, c3 = st.columns(3)
    c1.button("Add dataset", on_click=_on_add_dataset, width="stretch")
    with c2.popover("Clear points", disabled=n_points == 0, width="stretch"):
        st.write(f"Remove all {n_points} points from **{active['name']}**?")
        st.button("Yes, clear them", on_click=_clear_points, type="primary")
    with c3.popover("Delete dataset", width="stretch"):
        st.write(f"Delete **{active['name']}** and its {n_points} points?")
        st.button("Yes, delete it", on_click=_delete_dataset, type="primary")
    st.caption("Each dataset gets its own colour. Undo a click with **Undo last point** under the plot.")


def view_box():
    st.markdown("**Zoom & rotation**")
    zoom_panel()

    st.slider("Rotate the plot (degrees, + = counter-clockwise)",
              -MAX_ROTATION, MAX_ROTATION, step=0.1, key="rotation_angle")
    tilts = axis_tilts(st.session_state["calibration_points"])
    measured = [tilts[k] for k in ("x", "y") if k in tilts]
    c1, c2 = st.columns(2)
    c1.button("Straighten automatically", on_click=_auto_straighten, disabled=not measured,
              help="Uses the calibration points to level the axes.", width="stretch")
    c2.button("Reset rotation", on_click=_reset_rotation, width="stretch")
    st.checkbox("Show alignment grid", key="show_grid")

    if measured:
        scan_tilt = sum(measured) / len(measured)
        text = (f"Scan tilt: {scan_tilt:+.2f}° · on screen now: "
                f"{scan_tilt + st.session_state['rotation_angle']:+.2f}°")
        if "between" in tilts:
            text += f" · angle between axes: {tilts['between']:.1f}° (should be near 90°)"
        st.caption(text)
    st.caption("Tilted scans give correct values without straightening: the calibration follows "
               "the axes you clicked. Straightening only makes it easier to follow the lines.")


def table_box():
    active = active_dataset()
    calibration, _ = get_calibration()
    st.markdown(f"**Points in {active['name']}**")
    points_editor(active, calibration)
    st.caption("Edit a value to move its point on the plot. Select rows and press Delete to "
               "remove them, or type a new point in the empty row at the bottom."
               + ("" if calibration else " Values are in pixels until the calibration is finished."))


def csv_box():
    st.markdown("**CSV file**")
    calibration, _ = get_calibration()
    if calibration is None:
        st.caption("Available once the calibration is finished.")
        return

    st.checkbox("Sort each dataset's points by x", key="sort_by_x",
                help="Otherwise points are listed in the order you clicked them.")
    rows = csv_rows(st.session_state["datasets"], calibration, *axis_names(),
                    st.session_state["sort_by_x"])
    if not rows[0]:
        st.caption("No points yet. Click along a line on the plot to add some.")
        return

    st.caption("Row 1: dataset names. Row 2: axis labels. Then the x and y values of each point.")
    show_csv_table(rows)
    stem = st.session_state.get("image_name", "graph").rsplit(".", 1)[0]
    st.download_button("Download CSV", data=rows_to_csv(rows), file_name=f"{stem}_data.csv",
                       mime="text/csv", type="primary", on_click="ignore")


def main():
    st.set_page_config(page_title="Plot Digitizer", layout="wide")
    init_state()
    st.title("Plot Digitizer")
    with st.expander("How to use this app"):
        st.markdown(HOW_TO)

    if image_upload_section() is None:
        return

    plot_section()
    st.divider()

    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        axes_box()
    with c2.container(border=True):
        datasets_box()
    with c3.container(border=True):
        view_box()

    c1, c2 = st.columns([1, 2])
    with c1.container(border=True):
        table_box()
    with c2.container(border=True):
        csv_box()


if __name__ == "__main__":
    main()