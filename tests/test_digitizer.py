"""Tests for the plot digitizer's calibration maths, CSV layout and image loading.

Run with:  pytest
"""

import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402

# Pixel positions used for a simple, square plot: origin at (100, 400),
# x-axis tick at (500, 400), y-axis tick at (100, 100).
POINTS = {"origin": (100, 400), "x_axis": (500, 400), "y_axis": (100, 100)}


def test_linear_calibration():
    cal = app.build_calibration(POINTS, (0, 10), (0, 30), False, False)
    xs, ys = app.pixel_to_data(cal, [(300, 250), (100, 400), (500, 100)])
    np.testing.assert_allclose(xs, [5, 0, 10])
    np.testing.assert_allclose(ys, [15, 0, 30])


def test_log_log_calibration_round_trip():
    cal = app.build_calibration(POINTS, (1, 1000), (10, 1e4), True, True)
    xs, ys = app.pixel_to_data(cal, [(300, 250)])
    assert xs[0] == pytest.approx(10 ** 1.5)
    assert ys[0] == pytest.approx(10 ** 2.5)
    assert app.data_to_pixel(cal, xs[0], ys[0]) == pytest.approx((300, 250))


def test_semi_log_calibration():
    cal = app.build_calibration(POINTS, (0, 10), (1, 100), False, True)
    xs, ys = app.pixel_to_data(cal, [(300, 250)])
    assert xs[0] == pytest.approx(5)
    assert ys[0] == pytest.approx(10)


def test_rotated_scan_gives_same_values():
    t = math.radians(10)

    def rotate(p):
        dx, dy = p[0] - 100, p[1] - 400
        return (100 + dx * math.cos(t) + dy * math.sin(t),
                400 - dx * math.sin(t) + dy * math.cos(t))

    cal = app.build_calibration({k: rotate(p) for k, p in POINTS.items()},
                                (0, 10), (0, 30), False, False)
    xs, ys = app.pixel_to_data(cal, [rotate((300, 250))])
    assert xs[0] == pytest.approx(5)
    assert ys[0] == pytest.approx(15)


@pytest.mark.parametrize("x_values, y_values, x_log, y_log", [
    ((5, 5), (0, 1), False, False),     # same x values
    ((0, 1), (0, 1), True, False),      # zero on a log axis
    ((1, 10), (-1, 10), False, True),   # negative on a log axis
])
def test_bad_calibration_values_are_rejected(x_values, y_values, x_log, y_log):
    with pytest.raises(ValueError):
        app.build_calibration(POINTS, x_values, y_values, x_log, y_log)


def test_collinear_calibration_points_are_rejected():
    points = {"origin": (0, 0), "x_axis": (100, 0), "y_axis": (200, 1)}
    with pytest.raises(ValueError):
        app.build_calibration(points, (0, 1), (0, 1), False, False)


def test_missing_calibration_point_is_reported():
    with pytest.raises(ValueError, match="Y-axis point"):
        app.build_calibration({"origin": (0, 0), "x_axis": (1, 0)}, (0, 1), (0, 1), False, False)


def test_screen_view_round_trip_with_zoom_and_rotation():
    img = Image.new("RGB", (2000, 1500), "white")
    display = img.resize((1000, 750))
    view = app.ScreenView(display, img.size, angle=12.5, zoom=3, center=(900, 600),
                          get_source=lambda f: img if f == 1 else img.reduce(f))
    for p in [(900, 600), (950, 620), (880, 590)]:
        assert view.from_screen(view.to_screen(p)) == pytest.approx(p)


def test_csv_layout():
    cal = app.build_calibration(POINTS, (0, 10), (0, 30), False, False)
    datasets = [
        {"name": "Run A", "points": [(500, 100), (300, 250)]},
        {"name": "Run B", "points": [(100, 400)]},
        {"name": "Empty", "points": []},
    ]
    rows = app.csv_rows(datasets, cal, "Time (s)", "Voltage (V)", sort_by_x=True)
    assert rows == [
        ["Run A", "", "Run B", ""],
        ["Time (s)", "Voltage (V)", "Time (s)", "Voltage (V)"],
        ["5", "15", "0", "0"],
        ["10", "30", "", ""],
    ]
    assert app.rows_to_csv(rows).startswith(b"Run A,,Run B,")


def test_table_edits_move_points():
    cal = app.build_calibration(POINTS, (0, 10), (0, 30), False, False)
    changes = {"edited_rows": {"0": {"x": 10.0}}, "added_rows": [{"x": 0.0, "y": 30.0}],
               "deleted_rows": []}
    new_points, problems = app.apply_table_edits([(300, 250)], changes, cal)
    assert problems == []
    assert new_points[0] == pytest.approx((500, 250))
    assert new_points[1] == pytest.approx((100, 100))


@pytest.mark.parametrize("fmt, mode", [
    ("PNG", "RGB"), ("PNG", "RGBA"), ("PNG", "1"), ("PNG", "LA"),
    ("JPEG", "RGB"), ("JPEG", "L"), ("JPEG", "CMYK"),
    ("GIF", "P"),
    ("TIFF", "RGB"), ("TIFF", "I;16"),
])
def test_image_formats_load_as_rgb(fmt, mode):
    buffer = io.BytesIO()
    Image.new(mode, (40, 30)).save(buffer, fmt)
    img, info = app.load_image(buffer.getvalue())
    assert img.mode == "RGB"
    assert img.size == (40, 30)
    assert info["format"] == fmt


def test_greyscale_is_detected():
    buffer = io.BytesIO()
    Image.new("L", (10, 10), 128).save(buffer, "PNG")
    assert app.load_image(buffer.getvalue())[1]["is_greyscale"]

    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), (255, 0, 0)).save(buffer, "PNG")
    assert not app.load_image(buffer.getvalue())[1]["is_greyscale"]
