# Camera Geometry

A small camera geometry repository that implements projection matrix estimation and stereo vision reconstruction algorithms.

## Repository Layout

- `src/`
  - `projection.py` — estimate a camera projection matrix using 3D-to-2D correspondences
  - `stereo.py` — compute the fundamental matrix, epipoles, and triangulate 3D points from stereo pairs
  - `geometry.py` — homogeneous coordinate utilities and visualization helpers
- `datasets/`
  - `task1/` — 2D-3D correspondences for projection matrix estimation
  - `task23/` — stereo datasets with images and camera intrinsics
- `outputs/` — generated visualizations and results
- `requirements.txt` — Python dependencies
- `README.md` — project overview and usage

## Setup

Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the projection matrix estimation:

```bash
python src/projection.py
```

Run the stereo geometry pipeline:

```bash
python src/stereo.py
```

Generated visualizations are written to `outputs/`.

## What’s included

### Projection
- `src/projection.py` uses the Direct Linear Transform (DLT) to estimate the 3×4 camera projection matrix.
- Input data is in `datasets/task1/`.
- The script prints the projection matrix and average reprojection error.

### Stereo geometry
- `src/stereo.py` implements the normalized eight-point algorithm for the fundamental matrix.
- It computes epipoles and validates them.
- It also triangulates a 3D point cloud for selected datasets.
- Input data is in `datasets/task23/`.

### Utilities
- `src/geometry.py` provides homogeneous coordinate conversion, epipolar visualization, and point cloud plotting.

## Datasets

- `datasets/task1/`: `pts2d.txt` and `pts3d.txt`
- `datasets/task23/`: several stereo scenes such as `temple`, `xtrans`, `ztrans`, `zrtrans`, `zrtransrot`, `xyztrans`, `inwards`, and `reallyInwards`

Each stereo dataset includes:
- `im1.png`, `im2.png`
- `data.npz` with `pts1`, `pts2`, `K1`, `K2`

## Dependencies

- Python 3.8+
- numpy
- opencv-python
- matplotlib

## Notes

- The repository is organized for clarity and reproducibility.
- Scripts use relative paths from the repository root.
- `outputs/` is the landing zone for generated plots and visual results.

