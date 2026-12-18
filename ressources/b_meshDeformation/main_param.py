"""
x normalisé (11 valeurs dans [-1, 1]) -> nuage de points du profil.

    python3 main_param.py --x 0 0 0 0 0 0 0 0 0 0 0
    python3 main_param.py --file x.dat --out geo.dat
"""
import argparse
import numpy as np

import mod_param


def x_to_cloud(x_norm):
    """Retourne le nuage (1100, 2) en m, aux mêmes abscisses curvilignes pour tout x."""
    return mod_param.blade_cloud(x_norm).numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Nuage de points du profil pour x normalisé dans [-1, 1].")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--x", type=float, nargs=mod_param.N_X, help="11 valeurs dans [-1, 1]")
    g.add_argument("--file", help="fichier texte contenant les 11 valeurs")
    p.add_argument("--out", default="geo.dat", help="fichier de sortie (x y par ligne)")
    a = p.parse_args()

    x = np.loadtxt(a.file).reshape(-1) if a.file else a.x
    cloud = x_to_cloud(x)
    np.savetxt(a.out, cloud)
    print(f"{a.out} : {len(cloud)} points")
