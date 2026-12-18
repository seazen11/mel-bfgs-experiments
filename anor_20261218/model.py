"""Original-model stopping tests for a compact, positive definite BFGS metric."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
from collections import Counter
import math
import numpy as np


def norm(x):
    return float(np.linalg.norm(x))


class Metric:
    """Signed BFGS update as in the archived run_experiments.Metric, in a QR basis."""
    def __init__(self, gamma, pairs):
        self.gamma = float(gamma)
        self.low = self.high = self.gamma
        self.basis = None
        columns, signs = [], []
        for s, y in pairs:
            product = gamma * s
            if columns:
                W = np.column_stack(columns)
                product += W @ (np.asarray(signs) * (W.T @ s))
            columns.extend([product / math.sqrt(s @ product), y / math.sqrt(y @ s)])
            signs.extend([-1., 1.])
        if columns:
            Q, R = np.linalg.qr(np.column_stack(columns), mode="reduced")
            values, vectors = np.linalg.eigh((R * signs) @ R.T)
            self.eigen = self.gamma + values
            self.low = float(min(self.gamma, self.eigen.min()))
            self.high = float(max(self.gamma, self.eigen.max()))
            if self.low <= 0:
                raise ValueError("metric not positive definite")
            self.basis = Q @ vectors

    def apply(self, x, inverse=False):
        factor = 1 / self.gamma if inverse else self.gamma
        result = factor * x
        if self.basis is not None:
            value = 1 / self.eigen if inverse else self.eigen
            result += self.basis @ ((value - factor) * (self.basis.T @ x))
        return result

    def length(self, x, inverse=False):
        # Orthogonal coordinates avoid subtracting nearly equal quadratic forms.
        if self.basis is None:
            return norm(x) * math.sqrt(1 / self.gamma if inverse else self.gamma)
        a = self.basis.T @ x
        remainder = x - self.basis @ a
        values = 1 / self.eigen if inverse else self.eigen
        base = 1 / self.gamma if inverse else self.gamma
        return math.sqrt(base * (remainder @ remainder) + a @ (values * a))

    def transformed(self, alpha):
        if alpha * self.high >= 1:
            raise ValueError("forward-backward parameter out of range")
        out = Metric(self.gamma / (1 - alpha * self.gamma), [])
        out.basis = self.basis
        if self.basis is not None:
            out.eigen = self.eigen / (1 - alpha * self.eigen)
        out.high = self.high / (1 - alpha * self.high)
        out.low = self.low / (1 - alpha * self.low)
        return out


class Penalty:
    def __init__(self, name, weight=1.):
        self.name, self.weight = name, weight

    def value(self, z):
        if self.name == "orthant":
            return 0. if np.min(z) >= 0 else math.inf
        if self.name == "l1":
            return self.weight * np.sum(np.abs(z))
        return self.weight * np.linalg.norm(z.reshape(-1, 4), axis=1).sum()

    def pair(self, w, alpha):
        if self.name == "orthant":
            return np.maximum(w, 0.), np.minimum(w, 0.) / alpha
        threshold = alpha * self.weight
        if self.name == "l1":
            z = np.sign(w) * np.maximum(np.abs(w) - threshold, 0.)
            return z, np.clip(w / alpha, -self.weight, self.weight)
        blocks = w.reshape(-1, 4)
        radius = np.linalg.norm(blocks, axis=1, keepdims=True)
        unit = blocks / np.maximum(radius, 1e-300)
        z = unit * np.maximum(radius - threshold, 0.)
        u = np.where(radius > threshold, self.weight * unit, blocks / alpha)
        return z.ravel(), u.ravel()

    def derivative(self, w, alpha):
        """Return P action and (gamma I+(I-P)/alpha) inverse action."""
        if self.name == "orthant":
            radial = (w > 0.).astype(float)
        elif self.name == "l1":
            radial = (np.abs(w) > alpha * self.weight).astype(float)
        else:
            blocks = w.reshape(-1, 4)
            radius = np.linalg.norm(blocks, axis=1)
            unit = blocks / np.maximum(radius[:, None], 1e-300)
            radial = (radius > alpha * self.weight).astype(float)
            tangent = np.maximum(1 - alpha * self.weight / np.maximum(radius, 1e-300), 0.)

        def action(X, gamma=None):
            def scale(t):
                return t if gamma is None else 1 / (gamma + (1 - t) / alpha)
            if self.name != "group":
                d = scale(radial)
                return d * X if X.ndim == 1 else d[:, None] * X
            blocks = X.reshape(len(unit), 4, -1)
            along = unit[:, :, None] * np.sum(unit[:, :, None] * blocks, axis=1, keepdims=True)
            return (scale(radial)[:, None, None] * along +
                    scale(tangent)[:, None, None] * (blocks - along)).reshape(X.shape)
        return action


def newton_solve(B, P, rhs, direct=False):
    # Either B+(I-P)/alpha or I+P(B/gamma-I), by a small general solve.
    U = B.basis
    result = rhs.copy() if direct else P(rhs, B.gamma)
    if U is None:
        return result
    W = P(U) / B.gamma if direct else P(U, B.gamma)
    W = W * (B.eigen - B.gamma)
    core = np.eye(W.shape[1]) + U.T @ W
    return result - W @ np.linalg.solve(core, U.T @ result)


class Model:
    def __init__(self, x, grad, H, h, sigma):
        self.x, self.g, self.H, self.h, self.sigma = x, grad, H, h, sigma
        self.count = Counter()
        self.events = []
        self.last = {}
        self.v = x - H.apply(grad, True)

    def pair(self, w, alpha):
        self.count["prox"] += 1
        return self.h.pair(w, alpha)

    def check(self, z, u):
        self.count["tests"] += 1
        d = z - self.x
        R = self.g + self.H.apply(d) + u
        residual = self.H.length(R, True)
        step = self.H.length(d)
        self.last = dict(residual=residual, step=step, gap=.5 * residual**2)
        return residual <= self.sigma * step, R, residual, step

    def anchor(self):
        L = self.H.high
        p, u = self.pair(self.x - self.g / L, 1 / L)
        d = p - self.x
        R = self.g + self.H.apply(d) + u
        radius = .5 * self.H.length(R, True)
        center = self.H.length(d - .5 * self.H.apply(R, True))
        lower = L * (d @ d) / (center + radius) if center + radius > 0 else 0.
        return p, u, float(lower)

    def apg(self, limit=1000):
        y = previous = self.x
        momentum = 1.
        L = self.H.high
        for _ in range(limit):
            grad = self.g + self.H.apply(y - self.x)
            z, u = self.pair(y - grad / L, 1 / L)
            self.count["pg"] += 1
            if self.check(z, u)[0]:
                return z, u, "pass"
            new = .5 * (1 + math.sqrt(1 + 4 * momentum**2))
            if (y - z) @ (z - previous) > 0:
                new, y = 1., z
            else:
                y = z + ((momentum - 1) / new) * (z - previous)
            momentum, previous = new, z
        return z, u, "pg_limit"

    def direct(self, limit=200):
        # Proximal residual Newton, with a proximal-gradient fallback.
        H = self.H
        t = 1 / H.gamma
        y = self.x
        for _ in range(limit):
            grad = self.g + H.apply(y - self.x)
            w = y - t * grad
            z, u = self.pair(w, t)
            if self.check(z, u)[0]:
                return z, u, "pass"
            residual = y - z
            P = self.h.derivative(w, t)
            self.count["newton"] += 1
            try:
                d = newton_solve(H, P, -residual, direct=True)
                for j in range(20):
                    length = .5**j
                    trial = y + length * d
                    arg = trial - t * (self.g + H.apply(trial - self.x))
                    r = trial - self.pair(arg, t)[0]
                    self.count["search"] += 1
                    if norm(r) <= (1 - 1e-4 * length) * norm(residual):
                        y = trial
                        break
                else:
                    raise ArithmeticError
            except (ArithmeticError, np.linalg.LinAlgError):
                self.count["fallback"] += 1
                y = self.pair(y - grad / H.high, 1 / H.high)[0]
        return z, u, "direct_limit"

    def smooth(self, method, scale=.5, limit=200):
        H = self.H
        alpha = scale / H.high
        A = H.transformed(alpha) if method == "FBE" else H
        w = self.x.copy()
        stage = 0
        lower = None
        if method in ("Reset", "Wait"):
            p, dual, lower = self.anchor()
            if self.check(p, dual)[0]:
                return p, dual, "pass"
        for k in range(limit + 1):
            z, u = self.pair(w, alpha)
            passed, R, r, step = self.check(z, u)
            e = A.apply(w - self.v) + u
            E = H.length(e, True)
            b = alpha * H.length(u)
            theta = alpha * H.high / (1 + alpha * H.high)
            self.last.update(alpha=alpha, smooth=E, bias=b, stage=stage)
            if method == "Probe":
                if E <= 1e-11 * max(1., H.length(self.v)):
                    return z, u, "smooth"
            elif passed:
                return z, u, "pass"
            if k == limit:
                return z, u, "ssn_limit"
            if method == "Fixed" and E <= 1e-11 * max(1., H.length(self.v)):
                return z, u, "floor"
            switch = None
            if method in ("Reset", "Wait") and stage == 0:
                target = lower * self.sigma / (1 + self.sigma)
                ready = method == "Reset" or E <= .1 * b
                if ready and b - theta * E > self.sigma * (step + E):
                    switch = "excluded"
                elif E <= target / 4:
                    switch = "budget"
                if switch:
                    bound = 2 * H.length(u) + H.high * r
                    beta = min(alpha / 2, target / (2 * bound))
            elif method == "Geom" and E <= .5 * b:
                switch, beta = "geometric", alpha * .1
            if switch:
                if beta <= 0 or stage >= 16:
                    return z, u, "parameter_limit"
                event = dict(self.last, reason=switch, beta=beta, theta=theta, iteration=k)
                if method in ("Reset", "Wait"):
                    event.update(lower=lower, target=target, bound=bound)
                self.events.append(event)
                self.count["switch"] += 1
                stage += 1
                alpha = beta
                w = z + alpha * u
                continue
            P = self.h.derivative(w, alpha)
            self.count["newton"] += 1
            try:
                d = newton_solve(A, P, -e)
                if not np.isfinite(d).all() or e @ d >= 0:
                    raise ArithmeticError
            except (ArithmeticError, np.linalg.LinAlgError):
                d = -e / (A.high + 1 / alpha)
                self.count["fallback"] += 1
            # Difference formula avoids cancellation of two large quadratic values.
            Ad = A.apply(d)
            linear = float((e - u) @ d)
            old = self.h.value(z) + .5 * alpha * (u @ u)
            for j in range(45):
                t = .5**j
                point = w + t * d
                zn, un = self.pair(point, alpha)
                current = self.h.value(zn) + .5 * alpha * (un @ un)
                change = t * linear + .5 * t**2 * (d @ Ad) + (current - old)
                slack = 16 * np.finfo(float).eps * (1 + abs(old) + abs(current))
                self.count["search"] += 1
                if change <= 1e-4 * t * (e @ d) + slack:
                    w = point
                    break
            else:
                return z, u, "search_limit"

    def solve(self, method, scale=.5):
        if method == "APG":
            return self.apg()
        if method == "Direct":
            return self.direct()
        if method == "Tight":
            return self.smooth("Fixed", self.sigma)
        return self.smooth(method, scale)
