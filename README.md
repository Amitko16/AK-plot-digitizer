# Plot Digitizer

A one-page Streamlit web app that pulls x-y data out of an image of a graph when the raw
data isn't available, and exports it as a CSV file.

NE111 term project.

## Features

- **Image upload**: PNG, JPG/JPEG, GIF and TIFF, in colour or greyscale. Transparent images,
  palette GIFs, 16-bit TIFFs, CMYK JPEGs and rotated phone photos (EXIF) are all handled.
- **Calibration**: three clicks (origin, a point on the x-axis, a point on the y-axis) plus the
  values at those ticks. Each axis can be **linear or logarithmic** (log-log and semi-log plots).
- **Tilted scans**: the calibration follows the axes you click, so values are correct even if the
  scan is rotated. The view can also be straightened automatically or by hand.
- **Multiple datasets**: add, rename, switch, clear and delete datasets, each in its own colour.
  Undo the last point.
- **Editing**: a live table of the active dataset's points. Editing a value moves the point on the
  plot; rows can be added or deleted.
- **Zoom**: up to 8×, with pan buttons and an overview map for precise clicks.
- **CSV export**: row 1 holds the dataset names, row 2 the x and y axis labels, then the x and y
  values of each point. Points can be sorted by x.

## How to use

1. Upload a picture of your graph.
2. Under **Axes & calibration**, name the axes, choose linear or logarithmic, and type the values
   at the origin and at one labelled tick on each axis.
3. Click the plot on the origin, then on the x-axis tick, then on the y-axis tick.
4. Click along a line to add its points. Use **Add dataset** for each extra line.
5. Check or fix the points in the table, then press **Download CSV**.

A test image is included in [`examples/sample_linear_plot.png`](examples/sample_linear_plot.png)
(x from 0 to 10, y from 0 to 10; blue line y = 0.8x + 1, red curve y = 0.09x² + 0.5).

## Running locally

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run streamlit run src/app.py
```

Or with pip:

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

The app opens at <http://localhost:8501>.

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app from the repository with
   `src/app.py` as the main file. `requirements.txt` installs the dependencies.

## Tests

```bash
uv run pytest
```

The tests cover the calibration maths (linear, log, semi-log, rotated scans, zoomed views), the
CSV layout, table editing and loading each supported image format.

## Project layout

```
AK-plot-digitizer/
├── src/
│   └── app.py                   the Streamlit app (all of the code)
├── tests/
│   └── test_digitizer.py        pytest tests
├── examples/
│   └── sample_linear_plot.png   sample graph for trying the app
├── README.md                    this file
├── requirements.txt             dependencies for pip / Streamlit Community Cloud
├── pyproject.toml               project settings and dependencies for uv and pytest
├── uv.lock                      exact dependency versions for uv
├── .python-version              Python version used by uv
└── .gitignore                   files git leaves out
```

The files at the top level stay there because GitHub, pip, uv and Streamlit Community Cloud look
for them in the repository root.
