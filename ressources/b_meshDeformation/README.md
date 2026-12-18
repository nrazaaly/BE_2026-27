# blade_param

Profil d'aube paramétré par 11 variables, et déformation RBF du maillage SU2 associé.

```
main_param.py    x -> nuage de points du profil
mod_param.py     paramétrisation (B-spline, 11 points de contrôle déplacés selon la normale)
mod_deform.py    déformation RBF du maillage initial vers le nouveau profil
data/            CP.dat, knot.dat (B-spline de référence), mesh_baseline.su2 (maillage initial)
x.dat            exemple : x du profil de référence
```

Installation : `pip install torch numpy scipy`

## Utilisation

```bash
python3 main_param.py --x 0 0 0 0 0 0 0 0 0 0 0 --out geo.dat
python3 main_param.py --file x.dat --out geo.dat
python3 mod_deform.py --x 0 0 0 0 0 0 0 0 0 0 0 --meshInit data/mesh_baseline.su2 --meshDeform meshNew.su2
python3 mod_deform.py --file x.dat --meshInit data/mesh_baseline.su2 --meshDeform meshNew.su2
```

```python
from main_param import x_to_cloud
from mod_deform import deform

cloud = x_to_cloud(x)                                          # (1100, 2) en m
n_cells, quality = deform(x, "data/mesh_baseline.su2", "meshNew.su2")
```

Dans une boucle, `deform` ne lit le maillage initial et ne factorise le système RBF
qu'au premier appel (~0,2 s par maillage ensuite).

## Le vecteur x

- 11 valeurs normalisées dans [-1, 1] (les valeurs hors de cet intervalle sont ramenées à ±1).
- `x[k]` déplace le point de contrôle `CP` selon sa normale, de `x_min` (pour -1) à `x_max` (pour +1), linéairement :

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CP | 1 | 2 | 3 | 4 | 5 | 28 | 27 | 26 | 25 | 24 | 23 |
| x_min (mm) | -0.8 | -0.3 | -0.5 | -1.5 | -1.5 | -0.2 | -0.2 | -2 | -2 | -2 | -2 |
| x_max (mm) | 0.8 | 1 | 1 | 1.5 | 1.5 | 1 | 2 | 2 | 2 | 1.5 | 1.5 |

- `x[0]` déplace aussi les CP 0, 29 et 30 (bord de fuite).
- Les bornes ne sont pas symétriques : le profil de référence (déplacement nul) n'est **pas**
  `x = 0` mais `mod_param.X_REF` (valeurs dans `x.dat`).

## Sorties

- **Nuage** : 1100 points (x, y) en m. Le point i est à l'abscisse curviligne relative i/1100,
  en partant du bord de fuite, dans le même ordre pour tout x.
- **Maillage** : même topologie et mêmes marqueurs que le maillage initial, seules les coordonnées
  des nœuds changent. Les nœuds de paroi (`WALL`) sont placés sur le nouveau profil.
  `quality` = min(aire nouvelle / aire initiale) ; `quality <= 0` signifie des mailles retournées
  (cas de `x = +1` partout).

Le message `WARNING: blade <-> WALL-node matching residual is 1.370e-04` est normal : le maillage
initial a été construit sur le nuage de points d'origine, avant son approximation par la B-spline
(écart ≤ 0,14 mm).

Basé sur `_geo.py` et `_rbf.py` d'Alexandre Brun.
