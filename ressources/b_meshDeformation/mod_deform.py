"""
Vectorized PyTorch RBF mesh-deformation engine for the SU2 pipeline.

Design principle: a baseline mesh is built ONCE (see _mesh.py::init_baseline_mesh).
Every subsequent shape (design vector X) is handled purely by RBF deformation
of that baseline — the mesh topology is never regenerated.
"""

# Copie de b_alexandre/GaussianProcess/_su2/_tools/_rbf.py, inchangée sauf :
#   - imports directs de torch / numpy (au lieu de ..._utils) ;
#   - section "Interface simple" ajoutée à la fin (fonction deform + ligne de commande).
import io
import os
import time
import argparse
import numpy as np
import torch

import mod_param


# ---------------------------------------------------------------------
# RBF kernels (compact support, xi = distance / r, zero outside [0,1])
# ---------------------------------------------------------------------
def cp0_kernel(xi):
    """Wendland/Askey C0 compact-support kernel: (1-xi)^2, 0 for xi > 1."""
    return (1.0 - torch.clamp(xi, max=1.0)) ** 2


KERNELS = {"CP0": cp0_kernel}

# ---------------------------------------------------------------------
# SU2 parsing (done once, at baseline-mesh creation only)
# ---------------------------------------------------------------------
def _read_su2(path):
    """
    Parse an SU2 2D mesh file. Returns raw text lines plus numeric arrays
    needed to set up the RBF boundary-value problem.
    """
    with open(path, "r") as fin:
        data = fin.read().splitlines(True)

    drop = [i for i, l in enumerate(data) if l.strip() == "" or l.startswith("%")]
    for i in sorted(drop, reverse=True):
        del data[i]

    nElem = int(data[1].split()[1].split(",")[0])
    elem_lines = data[2:nElem + 2]

    nPoint = int(data[nElem + 2].split()[1].split(",")[0])
    point_lines = data[nElem + 3:nElem + 3 + nPoint]
    points = np.loadtxt(point_lines, dtype=np.float64)[:, :2]

    nBound = int(data[nElem + 3 + nPoint].split()[1].split(",")[0])

    def read_marker(n):
        name = data[n].split()[1].split(",")[0]
        num = int(data[n + 1].split()[1].split(",")[0])
        conn = np.loadtxt(data[n + 2:n + 2 + num], dtype=np.int64, ndmin=2)
        ids = np.unique(conn[:, 1:].reshape(-1))
        return name, num, ids

    n = nElem + 4 + nPoint
    bounds = {}
    for _ in range(nBound):
        name, num, ids = read_marker(n)
        n = n + num + 2
        bounds[name] = ids

    if "WALL" not in bounds:
        raise ValueError(f"No 'WALL' marker found in {path} — the RBF "
                         f"engine needs a WALL boundary to drive deformation.")

    # Element connectivity (triangles/quads)
    nnodes_per_type = {5: 3, 9: 4}
    elem_conn = None
    try:
        vtk0 = int(elem_lines[0].split()[0])
        nn = nnodes_per_type.get(vtk0)
        if nn is not None:
            tab = np.loadtxt(elem_lines, dtype=np.int64, ndmin=2)
            elem_conn = tab[:, 1:1 + nn]
    except Exception:
        elem_conn = None

    return {
        "data": data,
        "nElem": nElem,
        "nPoint": nPoint,
        "points": points,
        "bounds": bounds,
        "elem_conn": elem_conn,
    }


# ---------------------------------------------------------------------
# RBF system build / factorize / solve
# ---------------------------------------------------------------------
def _default_radius(xb):
    return (xb.max(dim=0).values - xb.min(dim=0).values).norm() * 1.5


def _factorize_rbf(xb, kernel, r):
    """
    Builds the RBF system matrix A (independent of the target displacements)
    and factorizes it once (LU). This is the expensive O(N^3) step; it must
    be done only once per baseline mesh / kernel / radius combination.
    """
    nb, d = xb.shape
    dtype, device = xb.dtype, xb.device
    N = nb + d + 1

    Phi = kernel(torch.cdist(xb, xb) / r)

    A = torch.zeros((N, N), dtype=dtype, device=device)
    A[:nb, :nb] = Phi
    A[:nb, nb] = 1.0
    A[:nb, nb + 1:nb + 1 + d] = xb
    A[nb, :nb] = 1.0
    A[nb + 1:nb + 1 + d, :nb] = xb.T

    LU, pivots = torch.linalg.lu_factor(A)
    return LU, pivots


def _solve_rbf(LU, pivots, db):
    """
    Cheap O(N^2) solve reusing a cached LU factorization for a new
    right-hand side (new boundary displacements).
    """
    nb, d = db.shape
    dtype, device = db.dtype, db.device
    N = LU.shape[0]

    D = torch.zeros((N, d), dtype=dtype, device=device)
    D[:nb, :] = db

    return torch.linalg.lu_solve(LU, pivots, D)


def _ensure_rbf_factorization(cache, kernel_name, r):
    """
    Returns (LU, pivots, r, kernel) for the requested kernel/radius, building
    and caching the factorization in `cache` on first use (or if a different
    kernel/radius is requested than what's currently cached). `cache` is
    mutated in place so repeated calls to deform_mesh in an optimization loop
    pay the O(N^3) factorization cost at most once.
    """
    kernel = KERNELS[kernel_name]
    xb = cache["xb"]

    if r is None:
        r = cache.get("_rbf_r") or _default_radius(xb)

    cached_ok = (
        cache.get("_rbf_LU") is not None
        and cache.get("_rbf_kernel_name") == kernel_name
        and cache.get("_rbf_r") is not None
        and float(cache["_rbf_r"]) == float(r)
    )

    if not cached_ok:
        LU, pivots = _factorize_rbf(xb, kernel, r)
        cache["_rbf_LU"] = LU
        cache["_rbf_pivots"] = pivots
        cache["_rbf_kernel_name"] = kernel_name
        cache["_rbf_r"] = float(r)

    return cache["_rbf_LU"], cache["_rbf_pivots"], cache["_rbf_r"], kernel


# ---------------------------------------------------------------------
# WALL <-> blade correspondence: continuous arc-length fraction instead of
# a discrete nearest-point snap.
# ---------------------------------------------------------------------
def _wall_fraction_from_polygon(xb_wall, blade_baseline):
    """
    For each WALL mesh node, finds its orthogonal projection onto the closed
    polygon defined by `blade_baseline` (edges i -> i+1 mod n) and returns
    the corresponding arc-length FRACTION in [0, 1).

    This fraction is a Lagrangian boundary coordinate: as long as the blade
    parametrization stays a uniform-arc-length closed curve (which
    `_resample_blade` guarantees), this fraction keeps pointing to "the same"
    physical location on the boundary even when the shape changes a lot
    locally. This is what the previous nearest-DISCRETE-POINT matching
    (`argmin` over blade sample points) could NOT guarantee: a WALL node
    sitting between two blade samples could get re-snapped to the wrong
    sample once local point density shifted under deformation — which is
    exactly what was corrupting the trailing-edge region, where control
    points have the largest admissible displacement range.
    """
    n = blade_baseline.shape[0]
    A = blade_baseline
    B = torch.roll(blade_baseline, shifts=-1, dims=0)
    AB = B - A
    AB_sq = (AB ** 2).sum(-1).clamp(min=1e-12)  # (n,)

    AP = xb_wall[:, None, :] - A[None, :, :]              # (M, n, 2)
    t = (AP * AB[None, :, :]).sum(-1) / AB_sq[None, :]     # (M, n)
    t_clamped = t.clamp(0.0, 1.0)

    proj = A[None, :, :] + t_clamped[..., None] * AB[None, :, :]  # (M, n, 2)
    dist2 = ((xb_wall[:, None, :] - proj) ** 2).sum(-1)            # (M, n)

    seg_idx = torch.argmin(dist2, dim=1)                                    # (M,)
    best_t = t_clamped.gather(1, seg_idx[:, None]).squeeze(1)               # (M,)
    best_dist = torch.sqrt(dist2.gather(1, seg_idx[:, None]).squeeze(1))    # (M,)

    frac = (seg_idx.to(xb_wall.dtype) + best_t) / n
    return frac, best_dist


def _blade_at_fraction(blade, frac):
    """
    Evaluates the closed, uniform-arc-length blade polygon at arbitrary
    fractional coordinates via linear interpolation between the two
    neighboring sample points. Cheap and fully vectorized.
    """
    n = blade.shape[0]
    idx_f = frac * n
    i0 = torch.floor(idx_f).long() % n
    i1 = (i0 + 1) % n
    w = (idx_f - torch.floor(idx_f)).unsqueeze(-1)
    return (1 - w) * blade[i0] + w * blade[i1]


# ---------------------------------------------------------------------
# Baseline cache construction (called once, from init_baseline_mesh)
# ---------------------------------------------------------------------
def build_baseline_cache(su2_path, blade_baseline, device="cpu", dtype=torch.float64,
                         kernel_name="CP0", r=None):
    """
    Parse the freshly-generated baseline mesh and build structures needed to
    deform it efficiently. Also pre-factorizes the RBF system once, so every
    later call to deform_mesh() only pays the cheap O(N^2) solve cost.
    """
    parsed = _read_su2(su2_path)
    bounds = parsed["bounds"]

    x = torch.as_tensor(parsed["points"], dtype=dtype, device=device)
    wall_ids = torch.as_tensor(bounds["WALL"], dtype=torch.long, device=device)

    other = [v for k, v in bounds.items() if k != "WALL"]
    if other:
        unique_other = np.unique(np.concatenate(other))
        fix_ids = torch.as_tensor(unique_other, dtype=torch.long, device=device)
    else:
        fix_ids = torch.zeros((0,), dtype=torch.long, device=device)

    all_b = torch.cat([fix_ids, wall_ids])
    n_fix = fix_ids.shape[0]

    all_b_np = all_b.cpu().numpy()
    ind_int_np = np.setdiff1d(np.arange(parsed["nPoint"]), all_b_np, assume_unique=False)
    ind_int = torch.as_tensor(ind_int_np, dtype=torch.long, device=device)

    xb = x[all_b]
    xb_wall = x[wall_ids]

    blade_baseline = torch.as_tensor(blade_baseline, dtype=dtype, device=device)

    # FIX: correspondance WALL <-> blade par fraction de longueur d'arc
    # (projection continue), plus robuste que l'ancien snap au point
    # discret le plus proche — voir _wall_fraction_from_polygon.
    wall_frac, wall_resid = _wall_fraction_from_polygon(xb_wall, blade_baseline)
    resid = wall_resid.max().item()

    bbox_size = (blade_baseline.max() - blade_baseline.min()).abs().item()
    if bbox_size > 0 and resid > 1e-4 * bbox_size:
        print(f"WARNING: blade <-> WALL-node matching residual is {resid:.3e}. "
              f"Verify blade resolution and geometry match baseline.")

    elem_conn = None
    if parsed["elem_conn"] is not None:
        elem_conn = torch.as_tensor(parsed["elem_conn"], dtype=torch.long, device=device)

    cache = {
        "data": parsed["data"],
        "nElem": parsed["nElem"],
        "nPoint": parsed["nPoint"],
        "x": x,
        "all_b": all_b,
        "n_fix": n_fix,
        "ind_int": ind_int,
        "xb": xb,
        "wall_ids": wall_ids,
        "wall_frac": wall_frac,
        "n_blade": blade_baseline.shape[0],
        "match_residual": resid,
        "elem_conn": elem_conn,
        "device": device,
        "dtype": dtype,
    }

    # Pré-factorisation du système RBF (coût O(N^3) payé une seule fois ici).
    _ensure_rbf_factorization(cache, kernel_name, r)

    return cache


# ---------------------------------------------------------------------
# RBF eval (interior point displacement)
# ---------------------------------------------------------------------
def _eval_rbf(x, xb, coeffs, kernel, r, chunk=100_000):
    nb, d = xb.shape
    alpha = coeffs[:nb, :]
    bias = coeffs[nb, :]
    linear = coeffs[nb + 1:nb + 1 + d, :]

    if x.shape[0] == 0:
        return torch.zeros((0, d), dtype=x.dtype, device=x.device)

    out = torch.empty((x.shape[0], d), dtype=x.dtype, device=x.device)
    for s in range(0, x.shape[0], chunk):
        xs = x[s:s + chunk]
        phi = kernel(torch.cdist(xs, xb) / r)
        out[s:s + chunk] = phi @ alpha + xs @ linear + bias
    return out


# ---------------------------------------------------------------------
# Quality check
# ---------------------------------------------------------------------
def _min_signed_area_ratio(x_base, x_new, elem_conn):
    if elem_conn is None or elem_conn.shape[1] != 3:
        return None

    def signed_area(x):
        p0, p1, p2 = x[elem_conn[:, 0]], x[elem_conn[:, 1]], x[elem_conn[:, 2]]
        e1, e2 = p1 - p0, p2 - p0
        return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

    a0 = signed_area(x_base)
    a1 = signed_area(x_new)

    a0_safe = torch.where(a0.abs() < 1e-15, torch.tensor(1e-15, dtype=a0.dtype, device=a0.device), a0)
    return (a1 / a0_safe).min().item()


# ---------------------------------------------------------------------
# Fast SU2 writer
# ---------------------------------------------------------------------
def _write_su2_fast(path, cache, x_new):
    data = cache["data"]
    nElem, nPoint = cache["nElem"], cache["nPoint"]
    x_np = x_new.detach().cpu().numpy()

    idx = np.arange(nPoint)[:, None]
    formatted_points = np.hstack([x_np, idx])

    # FIX/OPTIM: écriture vectorisée via np.savetxt sur un buffer mémoire,
    # au lieu d'une f-string par point en pur Python (beaucoup plus rapide
    # sur des maillages de plusieurs dizaines/centaines de milliers de nœuds).
    buf = io.StringIO()
    np.savetxt(buf, formatted_points, fmt="%.10f\t%.10f\t%d")
    point_lines = buf.getvalue().splitlines(keepends=True)

    new_data = list(data)
    new_data[nElem + 3:nElem + 3 + nPoint] = point_lines
    with open(path, "w") as fout:
        fout.writelines(new_data)


# ---------------------------------------------------------------------
# Public entry point — the ONLY function used in the optimization loop
# ---------------------------------------------------------------------
def deform_mesh(cache, blade_new, out_path, kernel_name="CP0", r=None,
                quality_check=True, t=False):
    """
    Deforms baseline mesh towards a new blade shape. Never touches the mesh
    topology — only moves nodes. The RBF system matrix is factorized once
    (in build_baseline_cache, or lazily here on first use) and reused across
    every call, so this function only pays a cheap O(N^2) solve.
    """
    t0 = time.time()
    dtype, device = cache["dtype"], cache["device"]

    blade_new = torch.as_tensor(blade_new, dtype=dtype, device=device)

    if blade_new.shape[0] != cache.get("n_blade"):
        raise ValueError(
            f"Dimension mismatch: 'blade_new' has {blade_new.shape[0]} points, "
            f"but baseline cache was built with {cache.get('n_blade')} blade points. "
            f"The blade discretization (n_blade) must stay fixed across the "
            f"optimization loop since we never regenerate the mesh topology."
        )

    # FIX: interpolation continue en fraction de longueur d'arc (au lieu de
    # `blade_new[cache["perm"]]`, un snap sur un indice discret figé à la
    # construction du cache). Reste correcte même si la déformation locale
    # (typiquement au bord de fuite) redistribue fortement la densité de
    # points le long de la nouvelle courbe.
    xb_wall_new = _blade_at_fraction(blade_new, cache["wall_frac"])

    xb = cache["xb"]
    n_fix = cache["n_fix"]
    db = torch.zeros_like(xb)
    db[n_fix:, :] = xb_wall_new - xb[n_fix:, :]

    LU, pivots, r_used, kernel = _ensure_rbf_factorization(cache, kernel_name, r)
    coeffs = _solve_rbf(LU, pivots, db)

    x = cache["x"]
    ind_int = cache["ind_int"]
    dx_int = _eval_rbf(x[ind_int], xb, coeffs, kernel, r_used)

    x_new = x.clone()
    x_new[ind_int] += dx_int
    x_new[cache["all_b"][n_fix:], :] = xb_wall_new

    quality = None
    if quality_check and cache["elem_conn"] is not None:
        quality = _min_signed_area_ratio(x, x_new, cache["elem_conn"])
        if quality is not None and quality <= 0.0:
            print(f"WARNING: RBF deformation produced inverted element(s) "
                  f"(min signed-area ratio = {quality:.3e}).")

    _write_su2_fast(out_path, cache, x_new)

    n_cells = cache["elem_conn"].shape[0] if cache["elem_conn"] is not None else cache["nElem"]

    if t:
        print(f"RBF deform: {time.time() - t0:.4f} s "
              f"({x.shape[0]} nodes, {xb.shape[0]} boundary ctrl pts)")

    return n_cells, quality


# ---------------------------------------------------------------------
# Interface simple (ajout)
# ---------------------------------------------------------------------
_CACHES = {}


def get_cache(mesh_init, n_blade=mod_param.N_BLADE):
    """Lit le maillage initial et factorise le système RBF, une seule fois par maillage."""
    key = (os.path.abspath(mesh_init), n_blade)
    if key not in _CACHES:
        blade_ref = mod_param.blade_cloud(mod_param.X_REF, n_blade)   # profil x = 0 mm
        _CACHES[key] = build_baseline_cache(mesh_init, blade_ref)
    return _CACHES[key]


def deform(x_norm, mesh_init, mesh_deform, n_blade=mod_param.N_BLADE):
    """
    x normalisé (11 valeurs dans [-1, 1]) -> maillage déformé écrit dans mesh_deform.
    Retourne (nombre de mailles, qualité) ; qualité = min(aire nouvelle / aire
    initiale) sur les mailles, <= 0 signifie des mailles retournées.
    """
    cache = get_cache(mesh_init, n_blade)
    return deform_mesh(cache, mod_param.blade_cloud(x_norm, n_blade), mesh_deform)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Déforme un maillage SU2 pour le profil x (normalisé dans [-1, 1]).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--x", type=float, nargs=mod_param.N_X, help="11 valeurs dans [-1, 1]")
    g.add_argument("--file", help="fichier texte contenant les 11 valeurs")
    p.add_argument("--meshInit", default=os.path.join(mod_param.root, "mesh_baseline.su2"), help="maillage du profil de référence")
    p.add_argument("--meshDeform", default="meshNew.su2", help="maillage déformé (sortie)")
    a = p.parse_args()

    x = np.loadtxt(a.file).reshape(-1) if a.file else a.x
    n_cells, quality = deform(x, a.meshInit, a.meshDeform)
    print(f"{a.meshDeform} : {n_cells} mailles, qualité min = {quality:.3f}")