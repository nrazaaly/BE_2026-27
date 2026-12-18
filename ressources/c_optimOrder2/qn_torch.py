"""Quasi-Newton optimizers for PyTorch, with the Zoom line search (strong Wolfe).

BFGS, DFP, Broyden, SSBFGS, SSDFP, SSBroyden: a PyTorch port of the JAX library
ssbroyden-optimistix 0.2.1 (I. Bioli, M. Mendibe Abarrategi, Apache-2.0,
https://github.com/IvanBioli/ssbroyden_optimistix), with its default settings: inverse
Hessian H (dense n x n), alpha="geometric", initial_scaling=True, Zoom(c1=1e-4, c2=0.9,
c3=1e-6, initial_guess_strategy="one"). Validated against it in
e_bench_qn/validate_qn_torch.py (same iterates, same number of evaluations).

Usage, like torch.optim.LBFGS (one parameter group, full batch):

    optimizer = qn_torch.SSBroyden(model.parameters())
    def closure():
        optimizer.zero_grad()
        loss = loss_fn(model(X), Y)
        loss.backward()
        return loss
    for it in range(n_iter):
        loss = optimizer.step(closure)       # one accepted iteration (line search inside)

`step` returns the loss at the new iterate (a float) and leaves the model there.
Counters: `optimizer.n_iter` (accepted iterations), `optimizer.n_evals` (calls of the
closure = loss + gradient evaluations), `optimizer.failed_searches`. `optimizer.stalled`
is True when a line search found no decrease (the iterate cannot move any more), and
`optimizer.converged` when the rtol/atol criterion is met (never with rtol = atol = 0).

Memory: H has n^2 entries (n = number of parameters): 32 MB for n = 2000 in float64.
"""
import numpy as np
import torch

METHODS = ("BFGS", "DFP", "Broyden", "SSBFGS", "SSDFP", "SSBroyden")


class QuasiNewton(torch.optim.Optimizer):
    def __init__(self, params, method="SSBroyden", rtol=0.0, atol=0.0, initial_scaling=True,
                 c1=1e-4, c2=0.9, c3=1e-6, max_stepsize=1.0, increase_factor=1.5,
                 initial_guess_strategy="one", min_interval_length=1e-6, min_stepsize=1e-6,
                 line_search_max_steps=30, exact=False, dtype=None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if initial_guess_strategy not in ("one", "keep", "increase"):
            raise ValueError("initial_guess_strategy must be 'one', 'keep' or 'increase'")
        super().__init__(params, {})
        if len(self.param_groups) != 1:
            raise ValueError("QuasiNewton supports one parameter group only")
        self._params = [p for p in self.param_groups[0]["params"] if p.requires_grad]
        self.method, self.rtol, self.atol, self.initial_scaling = method, rtol, atol, initial_scaling
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.max_stepsize, self.increase_factor = max_stepsize, increase_factor
        self.initial_guess_strategy = initial_guess_strategy
        self.min_interval_length, self.min_stepsize = min_interval_length, min_stepsize
        self.line_search_max_steps = line_search_max_steps
        self.exact = exact                             # JAX's operation order (validation only, slower)
        self.dtype = dtype                             # e.g. torch.float64: optimizer in float64, model in float32
        self.n = sum(p.numel() for p in self._params)
        self.H = None                                  # allocated at the first step
        self.n_iter = self.n_evals = self.failed_searches = 0
        self.converged = self.stalled = False

    def __repr__(self):
        return f"{self.method}({self.n:,} parameters, H: {self.n}x{self.n})"

    # ---- parameters <-> flat vector, evaluation of the closure
    def _get_x(self):
        x = torch.cat([p.detach().reshape(-1) for p in self._params])
        return x if self.dtype is None else x.to(self.dtype)

    def _set_x(self, x):
        i = 0
        for p in self._params:
            k = p.numel()
            p.copy_(x[i:i + k].view_as(p))
            i += k

    def _eval(self, closure, x):
        self._set_x(x)
        with torch.enable_grad():
            f = closure()
        f = float(f.detach()) if torch.is_tensor(f) else float(f)
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                       for p in self._params])
        if self.dtype is not None:
            g = g.to(self.dtype)
        self.n_evals += 1
        return f, g

    # dot products and H @ v: BLAS by default; with exact=True, plain products then sums
    def _dot(self, a, b):
        return float((a * b).sum()) if self.exact else float(a @ b)

    def _mv(self, v):
        return (self.H * v).sum(1) if self.exact else self.H @ v

    def _initial_stepsize(self, previous):
        a = {"one": 1.0, "keep": previous, "increase": previous * self.increase_factor}[self.initial_guess_strategy]
        if a <= self.min_stepsize:
            a = self.max_stepsize
        return min(a, self.max_stepsize)

    # ---- one accepted iteration
    @torch.no_grad()
    def step(self, closure):
        if self.H is None:                             # start: f, g at x0, H = I, direction -g
            x = self._get_x()
            self.f, self.g = self._eval(closure, x)
            self.x = x
            self.H = torch.eye(self.n, dtype=x.dtype, device=x.device)
            self.p = -self.g
            self.first = self.initial_scaling          # the first update uses the initial scaling
            self.next_stepsize = self._initial_stepsize(0.0)
        if self.converged or self.stalled:
            return self.f

        a, x_new, f_new, g_new, stay = self._line_search(closure)
        s, y = x_new - self.x, g_new - self.g
        self._update_H(s, y)
        f_old = self.f
        self.x, self.f, self.g = x_new, f_new, g_new
        self.p = -self._mv(g_new)                      # new direction
        self.next_stepsize = self._initial_stepsize(a)
        self.n_iter += 1
        self.stalled = stay
        if self.rtol > 0 or self.atol > 0:             # Cauchy criterion of Optimistix (max norm)
            y_scale = self.atol + self.rtol * x_new.abs()
            f_scale = self.atol + self.rtol * abs(f_new)
            self.converged = bool((s.abs() / y_scale).max() < 1) and abs(f_new - f_old) / f_scale < 1
        return f_new

    # ---- update of the inverse Hessian approximation H
    def _update_H(self, s, y):
        inner = self._dot(y, s)
        if not inner > torch.finfo(s.dtype).eps:      # first step / convergence: no update
            return
        H, m, o = self.H, self.method, torch.outer
        Hy = self._mv(y)
        yHy = self._dot(y, Hy)
        if m == "BFGS":          # H + (inner + yHy) s s^T / inner^2 - (Hy s^T + s Hy^T) / inner
            if self.exact:
                H.copy_((H + ((inner + yHy) * o(s, s)) * (1 / inner**2)) - (o(Hy, s) + o(s, Hy)) * (1 / inner))
                return
            beta, terms = 1.0, [(s, s, (inner + yHy) / inner**2), (Hy, s, -1 / inner), (s, Hy, -1 / inner)]
        elif m == "DFP":         # H + s s^T / inner - Hy Hy^T / yHy
            if self.exact:
                H.copy_((H + o(s, s) * (1 / inner)) - o(Hy, Hy) * (1 / yHy))
                return
            beta, terms = 1.0, [(s, s, 1 / inner), (Hy, Hy, -1 / yHy)]
        else:                    # self-scaling Broyden family (scalars in float64, inf/nan allowed)
            with np.errstate(all="ignore"):
                inner_, yHy_ = np.float64(inner), np.float64(yHy)
                rho = 1 / inner_
                hk = yHy_ * rho
                p = self.p                             # -H g at the previous iterate
                alpha = np.float64(self._dot(s, p) / self._dot(p, p))
                bk = -alpha * rho * np.float64(self._dot(s, self.g))
                eps = np.float64(torch.finfo(s.dtype).eps)
                ak = np.maximum(bk * hk - 1, eps)      # >= 0 in exact arithmetic
                if m == "SSBFGS":
                    theta = np.float64(0.0)
                elif m == "SSDFP":
                    theta = np.float64(1.0)
                else:                                  # Broyden, SSBroyden
                    ck = np.sqrt(np.abs(ak / (1 + ak)))
                    rhokm = np.minimum(1.0, hk * (1 - ck))
                    thetakm, thetakp = (rhokm - 1) / ak, 1 / rhokm
                    theta = np.maximum(thetakm, np.minimum(thetakp, (1 - bk) / bk))
                if m == "Broyden":
                    tau = np.float64(1.0)
                elif self.first:
                    tau = hk / (1 + ak * theta)
                else:
                    rhokk = np.minimum(1.0, 1 / bk)
                    sigmak = 1 + theta * ak
                    sigmaknm1 = np.abs(sigmak) ** (1.0 / (1.0 - self.n))
                    tau = (np.minimum(rhokk * sigmaknm1, sigmak) if theta <= 0
                           else rhokk * np.minimum(sigmaknm1, 1 / theta))
                finite = np.isfinite(rho) and np.isfinite(1 / tau) and np.isfinite(theta)
                self.first = False
                if not finite:                         # keep the old approximation
                    return
                if self.exact:   # the formulas of ssbroyden_optimistix, term by term, as XLA computes them
                    t, r = float(tau), float(rho)    # (XLA sometimes turns "array / x" into "array * (1 / x)")
                    if m == "SSBFGS":
                        H.copy_((H - (o(Hy, s) + o(s, Hy)) * (1 / inner)) * (1 / t) + ((inner + yHy / t) * o(s, s)) * (1 / inner**2))
                    elif m == "SSDFP":
                        H.copy_((H - o(Hy, Hy) / yHy) / t + o(s, s) / inner)
                    else:
                        v = s * r - Hy / yHy
                        phi = float((1 - theta) / (1 + ak * theta))
                        H.copy_((H - o(Hy, Hy) / yHy + o(v, v) * (phi * yHy)) / t + o(s, s) * r)
                    return
                if m == "SSBFGS":    # (H - (Hy s^T + s Hy^T) / inner) / tau + (inner + yHy / tau) s s^T / inner^2
                    terms = [(Hy, s, -1 / inner / tau), (s, Hy, -1 / inner / tau),
                             (s, s, (inner_ + yHy_ / tau) / inner_**2)]
                elif m == "SSDFP":   # (H - Hy Hy^T / yHy) / tau + s s^T / inner
                    terms = [(Hy, Hy, -1 / yHy_ / tau), (s, s, 1 / inner_)]
                else:                # (H - Hy Hy^T / yHy + phi yHy v v^T) / tau + rho s s^T
                    v = s * float(rho) - Hy / yHy
                    phi = (1 - theta) / (1 + ak * theta)
                    terms = [(Hy, Hy, -1 / yHy_ / tau), (v, v, phi * yHy_ / tau), (s, s, rho)]
                beta = float(1 / tau)
        U = torch.stack([u for u, _, _ in terms], 1)                     # (n, k)
        V = torch.stack([w * float(c) for _, w, c in terms], 1)          # (n, k)
        H.addmm_(U, V.T, beta=beta)                    # H = beta H + U V^T: one pass over H

    # ---- Zoom line search (strong Wolfe), along p from (x, f, g)
    def _decrease(self, a, f, slope, f0, slope0):
        err = f - f0 - self.c1 * a * slope0            # Armijo
        if self.c3 is not None:                        # approximate condition of Hager and Zhang
            approx = np.maximum(slope - (2 * self.c1 - 1) * slope0, f - f0 - self.c3 * abs(f0))
            err = np.minimum(approx, err)
        return err <= 0

    def _line_search(self, closure):
        x0, f0, p = self.x, self.f, self.p
        a = self.next_stepsize
        ls, interval, failed, safe = 0, False, False, 0.0
        d = None                                       # search direction, as Zoom rebuilds it
        while True:
            x_t = x0 + a * p
            if d is None:                              # (x_t - x0) / a: p up to rounding, as in JAX
                d = (x_t - x0) / a
                slope0 = self._dot(self.g, d)
                a_prev, f_prev, slope_prev = 0.0, f0, slope0   # last trial point
                lo, hi = (0.0, f0, slope0), (0.0, f0)          # (step, f, slope) and (step, f)
            f_t, g_t = self._eval(closure, x_t)
            if failed:                                 # previous search step failed: take the safe step
                return a, x_t, f_t, g_t, a <= 0.0
            slope_t = self._dot(g_t, d)
            dec = self._decrease(a, f_t, slope_t, f0, slope0)
            curv = self.c2 is None or abs(slope_t) <= self.c2 * abs(slope0)
            if not interval:                           # looking for an interval [lo, hi]
                if dec:
                    safe = a
                found_a = (not dec) or (f_t >= f_prev and ls > 0)
                found_b = (not found_a) and (not curv) and slope_t >= 0
                interval = found_a or found_b
                if found_a:
                    lo, hi = (a_prev, f_prev, slope_prev), (a, f_t)
                else:
                    lo, hi = (a, f_t, slope_t), (a_prev, f_prev)
                cubic = lo[:2]
                done = (dec and curv) or (a >= self.max_stepsize and not interval)
                failed = (ls + 1 >= self.line_search_max_steps) and not done
            else:                                      # zooming into the interval
                if dec and a > safe:
                    safe = a
                third = slope_t * (hi[0] - lo[0]) >= 0
                set_hi_to_mid = (not dec) or not (f_t < lo[1])
                set_lo_to_mid = dec and f_t < lo[1]
                set_hi_to_lo = set_lo_to_mid and third
                new_cubic = hi if (set_hi_to_mid or set_hi_to_lo) else lo[:2]
                new_hi = lo[:2] if set_hi_to_lo else ((a, f_t) if set_hi_to_mid else hi)
                lo = (a, f_t, slope_t) if set_lo_to_mid else lo
                hi, cubic = new_hi, new_cubic
                done = dec and curv
                too_short = abs(hi[0] - lo[0]) <= self.min_interval_length
                failed = ((ls + 1 >= self.line_search_max_steps) or (too_short and safe > 0)) and not done
            ls += 1
            a_prev, f_prev, slope_prev = a, f_t, slope_t
            if done:
                return a, x_t, f_t, g_t, False
            if failed:                                 # next trial: the safe step, or no move (0)
                self.failed_searches += 1
                a = safe if safe > 0 else 0.0
            elif interval:
                a = min(_interpolate(*lo, *hi, *cubic), self.max_stepsize)
            else:
                a = min(a * self.increase_factor, self.max_stepsize)


def _interpolate(lo, f_lo, slope_lo, hi, f_hi, c, f_c):
    """Minimum of the cubic through (lo, hi, c) with the slope at lo; else of the quadratic
    through (lo, hi); else the middle (from Optax / Optimistix)."""
    with np.errstate(all="ignore"):
        lo, f_lo, slope_lo, hi, f_hi, c, f_c = map(np.float64, (lo, f_lo, slope_lo, hi, f_hi, c, f_c))
        delta, left, right = abs(hi - lo), min(hi, lo), max(hi, lo)
        db, dc = hi - lo, c - lo                       # powers as products, like JAX's integer_pow
        r1, r2 = f_hi - f_lo - slope_lo * db, f_c - f_lo - slope_lo * dc
        t = db * dc
        denom = (t * t) * (db - dc)
        A = ((dc * dc) * r1 + (-(db * db)) * r2) / denom
        B = ((-((dc * dc) * dc)) * r1 + ((db * db) * db) * r2) / denom
        x_cubic = lo + (-B + np.sqrt(B * B - 3.0 * A * slope_lo)) / (3.0 * A)
        x_quad = lo + (-slope_lo * (db * db)) / (2 * (f_hi - f_lo - slope_lo * db))
        a = (lo + hi) / 2.0
        if left + 0.1 * delta < x_quad < right - 0.1 * delta:
            a = x_quad
        if left + 0.2 * delta < x_cubic < right - 0.2 * delta:
            a = x_cubic
    return float(a)


def BFGS(params, **kw): return QuasiNewton(params, "BFGS", **kw)
def DFP(params, **kw): return QuasiNewton(params, "DFP", **kw)
def Broyden(params, **kw): return QuasiNewton(params, "Broyden", **kw)
def SSBFGS(params, **kw): return QuasiNewton(params, "SSBFGS", **kw)
def SSDFP(params, **kw): return QuasiNewton(params, "SSDFP", **kw)
def SSBroyden(params, **kw): return QuasiNewton(params, "SSBroyden", **kw)
