# blade_param

Parameterized blade profile using 11 design variables, with RBF-based deformation of the associated SU2 mesh.

```text
main_param.py    x -> profile point cloud
mod_param.py     parameterization (B-spline, 11 control points displaced along their normals)
mod_deform.py    RBF deformation of the initial mesh to match the new profile
data/            CP.dat, knot.dat (reference B-spline), mesh_baseline.su2 (initial mesh)
x.dat            example: x vector for the reference profile
```

**Installation:** `pip install torch numpy scipy`

## Usage

```bash
python3 main_param.py --x 0 0 0 0 0 0 0 0 0 0 0 --out geo.dat
python3 main_param.py --file x.dat --out geo.dat
python3 mod_deform.py --x 0 0 0 0 0 0 0 0 0 0 0 --meshInit data/mesh_baseline.su2 --meshDeform meshNew.su2
python3 mod_deform.py --file x.dat --meshInit data/mesh_baseline.su2 --meshDeform meshNew.su2
```

```python
from main_param import x_to_cloud
from mod_deform import deform

cloud = x_to_cloud(x)                                          # (1100, 2) in m
n_cells, quality = deform(x, "data/mesh_baseline.su2", "meshNew.su2")
```

When called repeatedly in an optimization loop, `deform` reads the initial mesh and factorizes the RBF system only on the first call (~0.2 s per mesh thereafter).

## Design vector x

- 11 normalized values in [-1, 1] (values outside this range are clipped to ±1).
- `x[k]` displaces control point `CP` along its normal, from `x_min` (at -1) to `x_max` (at +1), using linear interpolation:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CP | 1 | 2 | 3 | 4 | 5 | 28 | 27 | 26 | 25 | 24 | 23 |
| x_min (mm) | -0.8 | -0.3 | -0.5 | -1.5 | -1.5 | -0.2 | -0.2 | -2 | -2 | -2 | -2 |
| x_max (mm) | 0.8 | 1 | 1 | 1.5 | 1.5 | 1 | 2 | 2 | 2 | 1.5 | 1.5 |

- `x[0]` also displaces CPs 0, 29 and 30 (trailing edge).
- The bounds are asymmetric: the reference profile (zero displacement) does **not** correspond to `x = 0`, but to `mod_param.X_REF` (values provided in `x.dat`).

## Outputs

- **Point cloud:** 1100 points (x, y) in m. Point *i* is located at the relative arc-length position *i/1100*, starting from the trailing edge. The point ordering is consistent for all design vectors.
- **Mesh:** same topology and markers as the initial mesh; only node coordinates are modified. Wall nodes (`WALL`) lie on the new profile.
- `quality` = minimum (new cell area / initial cell area). A value of `quality <= 0` indicates inverted cells (e.g. when all components of `x = +1`).