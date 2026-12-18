"""Reproduce all experiments from seed. Run with Python 3.12 and NumPy."""
from model import Metric, Penalty, Model, norm, np
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import platform
import time

METHODS = ["APG", "Direct", "Fixed", "Tight", "Geom", "Reset", "FBE"]
FAMILIES = ["l1", "orthant", "group"]


def graph(h, n, rng, boundary):
    width = 4 if h.name == "group" else 1
    a = rng.normal(size=(n // width, width))
    direction = a / np.linalg.norm(a, axis=1, keepdims=True)
    zero = rng.random((len(a), 1)) < .6
    radius = rng.uniform(.1, 1., size=zero.shape)
    normal = rng.uniform(.1, .9, size=zero.shape)
    if boundary:
        normal[::2] = 0 if h.name == "orthant" else 1
    if h.name == "orthant":
        return np.where(zero, 0., radius).ravel(), np.where(zero, -normal, 0.).ravel()
    return (direction * np.where(zero, 0., radius)).ravel(), (direction * np.where(zero, normal, 1.)).ravel()


def frozen(family, n, shape, seed):
    rng = np.random.default_rng(seed)
    h = Penalty(family)
    curvature = np.geomspace(1., shape, n)
    # Coordinatewise pre-scaling prevents all secants concentrating at the high end.
    pairs = []
    for _ in range(8):
        s = rng.normal(size=n) / np.sqrt(curvature)
        pairs.append((s, curvature * s))
    H = Metric(math.sqrt(shape), pairs)
    star, multiplier = graph(h, n, rng, seed % 2 == 1)
    g = multiplier * (-1.) - H.apply(star)
    return H, h, g, star, multiplier


def inspect_result(model, z, u, star, multiplier):
    H, h = model.H, model.h
    diff = z - star
    err = .5 * H.length(diff)**2 + h.value(z) - h.value(star) - multiplier @ diff
    complement = h.value(z) - u @ z
    if h.name == "orthant":
        dual_violation = max(0., float(u.max()))
    else:
        width = 4 if h.name == "group" else 1
        dual_violation = max(0., np.linalg.norm(u.reshape(-1, width), axis=1).max() - h.weight)
    assert abs(complement) < 1e-9 and dual_violation < 1e-10
    residual = H.apply(diff) + (u - multiplier)
    direct_gap = .5 * residual @ H.apply(residual, True)
    assert -1e-9 <= err <= direct_gap + 1e-9
    assert abs(direct_gap - model.last["gap"]) <= 1e-9 * (1 + direct_gap)
    for event in model.events:
        if event["reason"] in ("excluded", "budget"):
            assert event["lower"] <= H.length(star) + 1e-10
            assert event["beta"] * event["bound"] <= .5 * event["target"] + 1e-12
    return dict(error=err, distance=H.length(diff), dual_check=direct_gap,
                complement=complement, dual_violation=dual_violation)


def inner_batch(save, pilot):
    dimensions = [128] if pilot else [256, 2048]
    seeds = [10, 11] if pilot else range(10, 15)
    order = 0
    for n in dimensions:
        for shape in (10, 1000):
            for seed in seeds:
                for family in FAMILIES:
                    start = time.perf_counter()
                    H, h, g, star, mult = frozen(family, n, shape, seed)
                    common = dict(family=family, n=n, shape=shape, seed=seed,
                                  condition=H.high / H.low, star_step=H.length(star),
                                  generation=time.perf_counter() - start)
                    for scale in (.5, .05, .005, .0005):
                        model = Model(np.zeros(n), g, H, h, 1e-6)
                        z, u, status = model.solve("Probe", scale)
                        audit = inspect_result(model, z, u, star, mult)
                        save(dict(common, task="probe", scale=scale, status=status,
                                  counts=model.count, **model.last, **audit))
                    for sigma in (1e-3, 1e-6):
                        for rep in range(1 if pilot else 3):
                            offset = (order + rep * 2) % len(METHODS)
                            for method in METHODS[offset:] + METHODS[:offset]:
                                start = time.perf_counter()
                                model = Model(np.zeros(n), g, H, h, sigma)
                                z, u, status = model.solve(method)
                                elapsed = time.perf_counter() - start
                                audit = inspect_result(model, z, u, star, mult)
                                assert (status == "pass") == (model.last["residual"] <= sigma * model.last["step"])
                                save(dict(common, task="frozen", method=method, rep=rep, sigma=sigma,
                                          seconds=elapsed, status=status, counts=model.count,
                                          events=model.events, **model.last, **audit),
                                     z=z, u=u)
                        order += 1

class Loss:
    def __init__(self, family, n, seed):
        self.n, self.family = n, family
        rng = np.random.default_rng(seed)
        if family == "orthant":
            self.h = Penalty(family)
            self.diagonal = np.geomspace(1., 100., n)
            self.U = rng.normal(size=(n, 8)) / math.sqrt(n)
            self.L = 100 + np.linalg.norm(self.U, 2)**2
            self.mu = 1.
            self.star, self.dual = graph(self.h, n, rng, seed % 2 == 1)
            self.linear = self.hv(self.star) + self.dual
        else:
            samples = 400
            self.mu = .02
            self.width = 4 if family == "group" else 1
            A = rng.normal(size=(samples, n))
            for j in range(1, n):
                A[:, j] = .9 * A[:, j-1] + math.sqrt(.19) * A[:, j]
            A = (A - A.mean(0)) / A.std(0)
            predicted = A[:, :10] @ rng.normal(size=10)
            labels = np.where(rng.random(samples) < 1 / (1 + np.exp(-predicted)), 1., -1.)
            self.A = A * labels[:, None]
            self.L = np.linalg.norm(A, 2)**2 / (4 * samples) + self.mu
            v = self.A.mean(0).reshape(-1, self.width)
            self.h = Penalty(family, .05 * np.linalg.norm(v, axis=1).max())

    def hv(self, x):
        return self.diagonal * x + self.U @ (self.U.T @ x)

    def value(self, x):
        if self.family == "orthant":
            return .5 * x @ self.hv(x) - self.linear @ x
        return np.logaddexp(0., -self.A @ x).mean() + .5 * self.mu * (x @ x)

    def grad(self, x):
        if self.family == "orthant":
            return self.hv(x) - self.linear
        p = np.exp(-np.logaddexp(0., self.A @ x))
        return self.mu * x - self.A.T @ p / len(p)

    def gap(self, x):
        g = self.grad(x)
        if self.family == "orthant":
            assert np.min(x) >= 0
            W = self.U / self.diagonal[:, None]
            core = np.eye(8) + self.U.T @ W
            def upper(v):
                r = g + v
                ir = r / self.diagonal - W @ np.linalg.solve(core, W.T @ r)
                return .5 * r @ ir - v @ x
            v = np.minimum(-g, 0.)
            return min(upper(v), upper(np.where(x == 0., v, 0.)))
        a = g - self.mu * x
        dual = self.h.pair(-a, 1.)[1]
        return .5 * norm(g + dual)**2 / self.mu + self.h.value(x) - x @ dual


def run_outer(problem, method, sigma, tol=1e-7):
    n, L, h = problem.n, problem.L, problem.h
    x = np.zeros(n)
    y, momentum = x, 1.
    pairs = []
    gamma = (L + problem.mu) / 2
    counts = Counter()
    history = []
    status = "outer_limit"
    start = time.perf_counter()
    for k in range(601):
        gap = problem.gap(x)
        counts["outer_gap"] += 1
        if gap <= tol:
            status = "pass"
            break
        if k == 600:
            break
        if method == "R-FISTA":
            z = h.pair(y - problem.grad(y) / L, 1 / L)[0]
            counts["pg"] += 1
            counts["prox"] += 1
            new = .5 * (1 + math.sqrt(1 + 4 * momentum**2))
            if (y - z) @ (z - x) > 0:
                y, new = z, 1.
            else:
                y = z + ((momentum - 1) / new) * (z - x)
            momentum, x = new, z
            history.append(dict(gap=gap))
            continue
        g = problem.grad(x)
        H = Metric(gamma, pairs)
        if H.low < .1 * problem.mu or H.high > 10 * L:
            pairs = []
            H = Metric(gamma, pairs)
            counts["metric_reset"] += 1
        model = Model(x, g, H, h, sigma)
        z, u, inner = model.solve(method)
        counts.update(model.count)
        item = dict(gap=gap, inner=inner, events=model.events, last=model.last,
                    counts=model.count, high=H.high, low=H.low)
        history.append(item)
        if inner != "pass":
            counts["outer_fallback"] += 1
            z = h.pair(x - g / L, 1 / L)[0]
            counts["prox"] += 1
        d = z - x
        delta = g @ d + h.value(z) - h.value(x)
        if inner == "pass":
            squared = H.length(d)**2
            item["descent_slack"] = -delta - (1 - sigma) * squared
            assert item["descent_slack"] >= -1e-10 * (1 + squared)
        if delta >= 0:
            status = "non_descent"
            break
        old = problem.value(x) + h.value(x)
        for j in range(45):
            t = .5**j
            trial = x + t * d
            counts["outer_search"] += 1
            if problem.value(trial) + h.value(trial) <= old + 1e-4 * t * delta:
                break
        else:
            status = "line_search"
            break
        s, diff = trial - x, problem.grad(trial) - g
        if s @ diff > 1e-12 * norm(s) * norm(diff):
            gamma = float(np.clip((diff @ diff) / (s @ diff), .1 * problem.mu, 10 * L))
            pairs = (pairs + [(s, diff)])[-8:]
        item["step_length"] = t
        x = trial
    elapsed = time.perf_counter() - start
    return dict(status=status, gap=gap, seconds=elapsed, counts=counts,
                updates=k, history=history, x=x.tolist())


def outer_batch(save, pilot):
    order = 0
    for seed in ([21] if pilot else range(21, 26)):
        for family in FAMILIES:
            n = 128 if pilot else (2048 if family == "orthant" else 512)
            problem = Loss(family, n, seed)
            methods = METHODS + ["R-FISTA"]
            for rep in range(1 if pilot else 3):
                offset = (order + 3 * rep) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    data = run_outer(problem, method, .1)
                    save(dict(data, task="outer", n=n, method=method, rep=rep, family=family,
                              seed=seed, sigma=.1, L=problem.L, weight=problem.h.weight))
            order += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=False)
    meta = dict(python=platform.python_version(), numpy=np.__version__, cpu=platform.processor(),
                platform=platform.platform(), blas=np.__config__.CONFIG["Build Dependencies"]["blas"]["version"],
                threads=1, pilot=args.pilot, methods=METHODS, start=time.time(),
                hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [Path(__file__), Path(__file__).with_name("model.py")]})
    (args.folder / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    totals = Counter()
    with (args.folder / "raw.jsonl").open("x", encoding="utf-8") as f:
        def save(row, z=None, u=None):
            if z is not None and row["rep"] == 0:
                name = "pair_%04d.npz" % sum(totals.values())
                np.savez(args.folder / name, z=z, u=u)
                row["vectors"] = name
            totals[row["task"], row.get("method", "Probe"), row["status"]] += 1
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
        warm = Loss("group", 64, 101)
        for method in METHODS:
            Model(np.zeros(64), warm.grad(np.zeros(64)), Metric(1., []), warm.h, .1).solve(method)
        inner_batch(save, args.pilot)
        print("Completed matched models", totals, flush=True)
        outer_batch(save, args.pilot)
    print(totals, flush=True)


if __name__ == "__main__":
    main()
