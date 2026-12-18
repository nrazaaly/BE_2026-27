"""
Paramétrisation du profil : vecteur x (11 valeurs) -> nuage de points.

Copie de b_alexandre/GaussianProcess/_su2/_tools/_geo.py, inchangée sauf :
  - `root` pointe vers le dossier data/ à côté de ce fichier ;
  - section "Interface normalisée" ajoutée à la fin (x dans [-1, 1] et
    rééchantillonnage à abscisse curviligne uniforme, repris de _mesh.py).
"""
import os
import math
import warnings
import numpy as np
import torch
from scipy.interpolate import CubicSpline

# -------------------------------------------------------
# Paramètres de contrôle (x_min / x_max INCHANGÉS, comme demandé)
# -------------------------------------------------------
params = {
    'initial_val': torch.tensor(0.0010),
    'indCP': torch.tensor([1, 2, 3, 4, 5, 28, 27, 26, 25, 24, 23]),
    'x_min': torch.tensor([-0.8000, -0.3000, -0.5000, -1.5000, -1.5000, -0.2000, -0.2000,
                            -2.0000, -2.0000, -2.0000, -2.0000]),
    'x_max': torch.tensor([0.8000, 1.0000, 1.0000, 1.5000, 1.5000, 1.0000, 2.0000,
                           2.0000, 2.0000, 1.5000, 1.5000]),
    'dispType': torch.tensor([False, False, False, False, False, False, False,
                               False, False, False, False]),
    'linked': torch.tensor([True, False, False, False, False, False, False,
                             False, False, False, False]),
    # listLink est indexé par la POSITION k dans indCP/dispType/linked (0..10),
    # pas par l'indice du point de contrôle dans CP (voir funCP_x).
    'listLink': [[0, 29, 30], [], [], [], [], [], [], [], [], [], []],

    # --- FIX -------------------------------------------------------------
    # CP.dat est en mètres (corde ~0.03 m). x_min/x_max sont manifestement
    # exprimés dans une autre unité (l'ordre de grandeur ~0.2 à 2.0 est
    # cohérent avec des MILLIMÈTRES : quelques % à quelques dizaines de %
    # de la corde). Appliqué tel quel (en mètres) un déplacement de 0.01
    # suffit déjà à faire boucler la courbe sur elle-même près du bord de
    # fuite (points 0/1/29/30, très rapprochés) : c'est pour ça que seul
    # X = vecteur nul donnait un profil valide.
    # 'unit_scale' convertit x (exprimé dans l'unité de x_min/x_max) vers
    # l'unité de CP.dat avant de l'appliquer. Remets-le à 1.0 si tes
    # bornes sont en réalité déjà en mètres (auquel cas le vrai problème
    # est ailleurs, ex. CP.dat n'est pas à la bonne échelle).
    'unit_scale': 1e-3,
}

# -------------------------------------------------------
# B-Spline Basis (Cox-De Boor) - Vectorisée
# -------------------------------------------------------

def bspline_basis(t: torch.Tensor, knot: torch.Tensor, degree: int) -> torch.Tensor:
    """Calcule la matrice de base B-spline vectorisée."""
    device, dtype = t.device, t.dtype
    t = t.reshape(-1, 1)

    ncp = len(knot) - degree - 1

    t = torch.clamp(t, min=knot[0], max=knot[-degree - 1] - 1e-7)

    k_left = knot[:ncp]
    k_right = knot[1: ncp + 1]
    basis = ((t >= k_left) & (t < k_right)).to(dtype)

    for p in range(1, degree + 1):
        denom_left = knot[p: ncp + p] - knot[:ncp]
        mask_left = denom_left > 0
        inv_denom_left = torch.zeros_like(denom_left)
        inv_denom_left[mask_left] = 1.0 / denom_left[mask_left]
        term_left = (t - knot[:ncp]) * inv_denom_left * basis

        denom_right = knot[p + 1: ncp + p + 1] - knot[1: ncp + 1]
        mask_right = denom_right > 0
        inv_denom_right = torch.zeros_like(denom_right)
        inv_denom_right[mask_right] = 1.0 / denom_right[mask_right]

        basis_padded = torch.cat(
            [basis[:, 1:], torch.zeros((t.shape[0], 1), device=device, dtype=dtype)],
            dim=1,
        )
        term_right = (knot[p + 1: ncp + p + 1] - t) * inv_denom_right * basis_padded

        basis = term_left + term_right

    return basis


def pt_Bspline(t: torch.Tensor, knot: torch.Tensor, CP: torch.Tensor) -> torch.Tensor:
    degree = len(knot) - len(CP) - 1
    basis = bspline_basis(t, knot, degree)
    return basis @ CP

# -------------------------------------------------------
# Direction (normale) aux points de contrôle
# -------------------------------------------------------

def compute_directions(CP: torch.Tensor) -> torch.Tensor:
    """
    Reproduit EXACTEMENT directionCP(i) de l'original, vectorisé:
        v = CP[i-1] - CP[i+1]
        no = (-v_y, v_x) / |v|
    Défini seulement pour les points intérieurs (1 <= i <= n-2).
    """
    n = CP.shape[0]
    v = CP[:-2] - CP[2:]                     # v[i] <-> point d'indice (i+1)
    no = torch.zeros_like(v)
    no[:, 0] = -v[:, 1]
    no[:, 1] = v[:, 0]
    norm = torch.linalg.vector_norm(no, dim=1, keepdim=True)
    no = no / (norm + 1e-12)

    directions = torch.zeros_like(CP)
    directions[1:-1] = no
    return directions

# -------------------------------------------------------
# Validation / mise à l'échelle de x
# -------------------------------------------------------

def prepare_x(
    x,
    x_min: torch.Tensor,
    x_max: torch.Tensor,
    unit_scale: float,
    dtype: torch.dtype,
    device,
    strict: bool = False,
) -> torch.Tensor:
    """
    - Convertit x en tensor.
    - Vérifie que x est bien DANS [x_min, x_max] (les bornes du problème
      d'optimisation) : si strict=True, lève une erreur ; sinon, clippe et
      avertit (comportement par défaut, pour ne jamais planter en pleine
      boucle d'optim à cause d'un point légèrement hors bornes).
    - Applique unit_scale pour passer dans l'unité de CP.dat.
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=dtype, device=device)
    else:
        x = x.to(dtype=dtype, device=device)

    x_min = x_min.to(dtype=dtype, device=device)
    x_max = x_max.to(dtype=dtype, device=device)

    if x.shape != x_min.shape:
        raise ValueError(f"x doit avoir {x_min.shape[0]} composantes (une par indCP), reçu {tuple(x.shape)}")

    below = x < x_min
    above = x > x_max
    if below.any() or above.any():
        msg = (
            f"x hors bornes [x_min, x_max] aux indices "
            f"{torch.where(below | above)[0].tolist()} — valeurs clippées."
        )
        if strict:
            raise ValueError(msg)
        warnings.warn(msg)
        x = torch.clamp(x, min=x_min, max=x_max)

    return x * unit_scale

# -------------------------------------------------------
# Application des déplacements (Compatible Autograd)
# -------------------------------------------------------

def funCP_x(
    x: torch.Tensor,
    CP: torch.Tensor,
    indCP: torch.Tensor,
    dispType: torch.Tensor,
    linked: torch.Tensor = None,
    listLink: list = None,
) -> torch.Tensor:
    """
    x est supposé DÉJÀ mis à l'échelle (unité de CP.dat) et dans les bornes
    — voir prepare_x(). funCP_x reste purement géométrique.

    2 types de déplacement (choisis par point via dispType) :
      - x-Displacement:      CP_x[:,0] += x
      - Normal Displacement: CP_x      += x * direction

    Les points liés (listLink) reçoivent EXACTEMENT le même vecteur de
    déplacement que leur maître (translation rigide du groupe).
    """
    device = CP.device
    directions = compute_directions(CP)
    delta_CP = torch.zeros_like(CP)

    disp_bool = dispType.bool()

    mask_h = disp_bool
    if mask_h.any():
        ids_h = indCP[mask_h]
        disp_h = torch.stack([x[mask_h], torch.zeros_like(x[mask_h])], dim=1)
        delta_CP.index_add_(0, ids_h, disp_h)

    mask_n = ~disp_bool
    if mask_n.any():
        ids_n = indCP[mask_n]
        disp_n = x[mask_n].unsqueeze(1) * directions[ids_n]
        delta_CP.index_add_(0, ids_n, disp_n)

    if linked is not None and listLink is not None:
        linked_indices = torch.where(linked)[0]
        for k_tensor in linked_indices:
            k = int(k_tensor.item())
            if k >= len(listLink) or not listLink[k]:
                continue

            slaves = torch.tensor(listLink[k], device=device, dtype=torch.long)
            master_idx_in_CP = int(indCP[k].item())

            if dispType[k]:
                disp_slave = torch.zeros((len(slaves), 2), device=device, dtype=x.dtype)
                disp_slave[:, 0] = x[k]
            else:
                vec_i = x[k] * directions[master_idx_in_CP]
                disp_slave = vec_i.unsqueeze(0).expand(len(slaves), -1)

            delta_CP.index_add_(0, slaves, disp_slave)

    return CP + delta_CP

# -------------------------------------------------------
# Géométrie de la traîne
# -------------------------------------------------------

def genPointSemiCircle(P0: torch.Tensor, P1: torch.Tensor, N: int) -> torch.Tensor:
    if N is None or N <= 0:
        return torch.empty((0, 2), dtype=P0.dtype, device=P0.device)

    center = 0.5 * (P0 + P1)
    vec = P1 - P0
    radius = torch.linalg.vector_norm(vec) / 2.0

    u = vec / (2.0 * radius + 1e-12)
    v = torch.stack([-u[1], u[0]])

    theta = torch.linspace(0, math.pi, N + 2, device=P0.device, dtype=P0.dtype)[1:-1]

    circle = (center.unsqueeze(0)
              - radius * torch.cos(theta).unsqueeze(1) * u.unsqueeze(0)
              + radius * torch.sin(theta).unsqueeze(1) * v.unsqueeze(0))

    return circle


def genPointLine(P0: torch.Tensor, P1: torch.Tensor, N: int) -> torch.Tensor:
    """Reproduit np.linspace(P0[k],P1[k],N+2)[1:-1] de l'original, par axe."""
    if N is None or N <= 0:
        return torch.empty((0, 2), device=P0.device, dtype=P0.dtype)
    alpha = torch.linspace(0, 1, N + 2, device=P0.device, dtype=P0.dtype)[1:-1].unsqueeze(1)
    return (1 - alpha) * P0 + alpha * P1

# -------------------------------------------------------
# Construction finale
# -------------------------------------------------------

root = os.environ.get(
    "BLADE_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)


def constructBlade_x(
    x,
    Npts: int = 1000,
    N_circle: int = None,
    N_trail: int = 100,
    data_dir: str = None,
    strict_bounds: bool = False,
):
    data_dir = data_dir or root
    CP = torch.tensor(np.loadtxt(os.path.join(data_dir, "CP.dat")), dtype=torch.float64)
    knot = torch.tensor(np.loadtxt(os.path.join(data_dir, "knot.dat")), dtype=torch.float64)

    x = prepare_x(
        x,
        x_min=params['x_min'],
        x_max=params['x_max'],
        unit_scale=params['unit_scale'],
        dtype=CP.dtype,
        device=CP.device,
        strict=strict_bounds,
    )

    CP_x = funCP_x(x, CP, params['indCP'], params['dispType'], params['linked'], params['listLink'])

    t = torch.linspace(knot[0], knot[-1], Npts, device=CP.device, dtype=CP.dtype)

    if N_trail is None:
        trailing = genPointSemiCircle(CP_x[-1], CP_x[0], N_circle)
    else:
        trailing = genPointLine(CP_x[-1], CP_x[0], N_trail)

    return torch.cat([pt_Bspline(t, knot, CP_x), trailing], dim=0)


def create_geo(folder=None, n_blade=1000, X=None, plot=False, save=True, html=False, data_dir=None):
    if X is None:
        X = [0] * 11

    profile = constructBlade_x(x=X, Npts=n_blade, N_trail=100, data_dir=data_dir)

    if save:
        if folder is None:
            raise ValueError("`folder` doit être fourni si save=True")
        os.makedirs(folder, exist_ok=True)
        np.savetxt(os.path.join(folder, "geo.dat"), profile.detach().cpu().numpy(), delimiter=' ')

    return profile

# -------------------------------------------------------
# Interface normalisée (ajout)
# -------------------------------------------------------

N_X = len(params['indCP'])   # 11
N_BLADE = 1100               # comme new_case(res=1100) d'Alexandre


def norm_to_mm(x_norm):
    """x normalisé dans [-1, 1] -> x en mm dans [x_min, x_max] (linéaire)."""
    x_norm = torch.as_tensor(x_norm, dtype=torch.float64).reshape(-1)
    if x_norm.shape[0] != N_X:
        raise ValueError(f"x doit avoir {N_X} composantes, reçu {x_norm.shape[0]}")
    x_min, x_max = params['x_min'].double(), params['x_max'].double()
    return x_min + 0.5 * (x_norm + 1.0) * (x_max - x_min)


def mm_to_norm(x_mm):
    x_mm = torch.as_tensor(x_mm, dtype=torch.float64).reshape(-1)
    x_min, x_max = params['x_min'].double(), params['x_max'].double()
    return 2.0 * (x_mm - x_min) / (x_max - x_min) - 1.0


# Profil de référence (x = 0 mm, celui du maillage initial). Les bornes ne sont
# pas symétriques, donc ce n'est PAS x_norm = 0.
X_REF = mm_to_norm(torch.zeros(N_X))


def resample_blade(pts, n_blade=N_BLADE):
    """
    Rééchantillonne une courbe fermée en n_blade points à abscisse curviligne
    uniforme (s_i = i / n_blade de la longueur totale). Même calcul que
    _mesh.py::_resample_blade, mais sur un tableau au lieu de geo.dat.
    """
    pts = torch.as_tensor(pts, dtype=torch.float64)
    closed = torch.cat([pts, pts[:1]])

    dist = torch.sqrt(torch.sum(torch.diff(closed, dim=0) ** 2, dim=1))
    s = torch.cat([torch.tensor([0.0], dtype=torch.float64), torch.cumsum(dist, dim=0)])

    s_np = s.cpu().numpy()
    closed_np = closed.cpu().numpy()
    cs_x = CubicSpline(s_np, closed_np[:, 0], bc_type='periodic')
    cs_y = CubicSpline(s_np, closed_np[:, 1], bc_type='periodic')

    s_new = np.linspace(0, s_np[-1], n_blade + 1)[:-1]
    return torch.stack([torch.from_numpy(cs_x(s_new)), torch.from_numpy(cs_y(s_new))], dim=1)


def blade_cloud(x_norm, n_blade=N_BLADE):
    """
    x normalisé (11 valeurs dans [-1, 1]) -> nuage de points (n_blade, 2) en m.
    Le point i est toujours à la même abscisse curviligne relative i / n_blade,
    en partant du bord de fuite (CP[0]) : c'est ce nuage que mod_deform utilise.
    """
    profile = constructBlade_x(x=norm_to_mm(torch.clamp(torch.as_tensor(x_norm, dtype=torch.float64), -1.0, 1.0)),
                               Npts=n_blade, N_trail=100)
    return resample_blade(profile, n_blade)