"""Replay independent formulas on the stored pairs and outer outputs; print paired summaries."""
from experiments import np, Path, argparse, json, hashlib, Loss, frozen, METHODS
from statistics import median
from collections import Counter, defaultdict


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def verify(folder, rows):
    meta = json.loads((folder / "protocol.json").read_text())
    import zipfile
    with zipfile.ZipFile("formal_sources.zip") as archive:
        for source, expected in meta["hashes"].items():
            archived = archive.read(source)
            assert hashlib.sha256(archived).hexdigest() == expected
            if source == "experiments.py":
                assert Path(source).read_bytes() == archived
    verified = Counter()
    maxdiff = Counter()
    frozen_rows = [r for r in rows if r["task"] == "frozen"]
    outer = [r for r in rows if r["task"] == "outer"]
    probes = [r for r in rows if r["task"] == "probe"]
    assert (len(frozen_rows), len(outer), len(probes)) == (2520, 360, 240)
    keys = ("family", "n", "shape", "seed")
    probe_groups = grouped(probes, *keys)
    for case, group in grouped(frozen_rows, *keys).items():
        assert len(group) == 42
        family, n, shape, seed = case
        H, h, g, star, dual = frozen(*case)
        # Independent two-loop BFGS inverse and forward rank-one actions.
        rng = np.random.default_rng(seed)
        curvature = np.geomspace(1., shape, n)
        gamma = np.sqrt(shape)
        pairs = []
        def forward(v):
            w = gamma * v
            for s, y, Bs in pairs:
                w = w + y * ((y @ v)/(s @ y)) - Bs * ((Bs @ v)/(s @ Bs))
            return w
        def inverse(v):
            w = v.copy()
            factors = []
            for s, y, Bs in reversed(pairs):
                factors.append((s @ w)/(s @ y))
                w = w - factors[-1] * y
            w = w / gamma
            for s, y, Bs in pairs:
                w = w + s * (factors.pop() - (y @ w)/(s @ y))
            return w
        for _ in range(8):
            s = rng.normal(size=n) / np.sqrt(curvature)
            pairs.append((s, curvature*s, forward(s)))
        assert np.linalg.norm(forward(star) + g + dual) < 1e-9
        assert sorted(r["scale"] for r in probe_groups[case]) == [.0005, .005, .05, .5]
        probe = next(r for r in probe_groups[case] if r["scale"] == .5)
        for (_, _), triple in grouped(group, "method", "sigma").items():
            assert sorted(t["rep"] for t in triple) == [0, 1, 2]
            assert len({(t["status"],t["gap"],t["step"]) for t in triple}) == 1
            row = next(t for t in triple if t["rep"]==0)
            with np.load(folder / row["vectors"]) as data:
                z, u = data["z"], data["u"]
            if family == "orthant":
                assert min(z) >= 0 and max(u) <= 0
            else:
                width = 4 if family == "group" else 1
                assert np.linalg.norm(u.reshape(-1,width),axis=1).max() <= 1+1e-12
            assert abs(h.value(z) - z @ u) < 1e-9
            R = g + forward(z) + u
            two_gap = R @ inverse(R)
            diff = z-star
            error = .5 * diff @ forward(diff) + (h.value(z)-h.value(star)) - dual @ diff
            assert abs(.5*two_gap - row["gap"]) <= 1e-9*(1+row["gap"])
            assert -1e-9 <= error <= .5*two_gap+1e-9
            passed = two_gap <= row["sigma"]**2 * (z @ forward(z))
            assert passed == (row["status"] == "pass")
            maxdiff["inner"] = max(maxdiff["inner"], abs(.5*two_gap - row["gap"]))
            verified["pairs"] += 1
            if row["method"] == "Reset":
                for event in row["events"]:
                    if event["reason"] == "excluded":
                        assert probe["status"] == "smooth"
                        assert probe["bias"] - probe["smooth"] > row["sigma"] * (probe["step"] + probe["smooth"])
                        verified["exclusions"] += 1
    for (family, seed), group in grouped(outer, "family","seed").items():
        assert len(group) == 24
        problem = Loss(family, group[0]["n"], seed)
        for method, triple in grouped(group, "method").items():
            assert sorted(t["rep"] for t in triple) == [0,1,2]
            assert len({(t["status"],t["gap"]) for t in triple}) == 1
        for row in group:
            x = np.asarray(row["x"])
            if family == "orthant":
                d = x - problem.star
                assert x.min() >= 0 and .5*d @ problem.hv(d) - problem.dual @ d <= row["gap"]+1e-10
                g = problem.hv(d)-problem.dual
                V = problem.U/np.sqrt(problem.diagonal[:,None])
                Q, s, _ = np.linalg.svd(V,full_matrices=False)
                def upper(u):
                    r = (g+u)/np.sqrt(problem.diagonal)
                    return .5*(r@r - np.sum((Q.T@r)**2 * s**2/(1+s**2))) - u@x
                u = np.minimum(-g, 0.)
                gap = min(upper(u),upper(np.where(x==0,u,0.)))
            else:
                a = problem.A @ x
                p = 1/(1+np.exp(a))
                grad = -(problem.A.T @ p)/len(p)
                radii = np.linalg.norm(grad.reshape(-1,problem.width),axis=1)
                penalty = .5 * np.sum(np.maximum(0,radii-problem.h.weight)**2)/problem.mu
                entropy = np.mean(np.logaddexp(0,-a) + a*p)
                gap = problem.value(x) + problem.h.value(x) - entropy + penalty
            assert abs(gap-row["gap"]) <= 1e-10
            assert (gap <= 1e-7) == (row["status"]=="pass")
            maxdiff["outer"] = max(maxdiff["outer"],abs(gap-row["gap"]))
            verified["outer"] += 1
            for it in row["history"]:
                if it.get("inner") == "pass":
                    assert it["last"]["residual"] <= .1 * it["last"]["step"]
                    assert it["descent_slack"] >= -1e-9
                    verified["steps"] += 1
    print("checks",dict(verified),dict(maxdiff))


def summaries(rows):
    for task in ("frozen", "outer"):
        use = [r for r in rows if r["task"] == task]
        keys = ("family","n","shape","seed","sigma") if task == "frozen" else ("family","seed")
        med = []
        for triple in grouped(use, "method",*keys).values():
            med.append(sorted(triple,key=lambda r:r["seconds"])[1])
        print(task,"median of per-case medians, all cases including failures")
        for (method,), group in grouped(med, "method").items():
            print(method,Counter(r["status"] for r in group),
                  round(median(r["seconds"] for r in group)*1000,3),
                  {key:median(r["counts"].get(key,0) for r in group) for key in
                   ("prox","tests","newton","pg","switch","search","outer_fallback")},
                  "updates",median(r.get("updates",0) for r in group),
                  "total fallback",sum(r["counts"].get("outer_fallback",0) for r in group))
        for detail, group in grouped(med, "sigma" if task=="frozen" else "family").items():
            print(detail,[(k[0],sum(r["status"]=="pass" for r in rs),
                          round(median(r["seconds"] for r in rs)*1000,3),
                          median(r["counts"].get("newton",0) for r in rs))
                         for k, rs in grouped(group,"method").items()])
        both = []
        for case, group in grouped(med,*keys).items():
            a = {r["method"]:r for r in group}
            if a["Reset"]["status"]==a["Geom"]["status"]=="pass":
                both.append((a["Reset"],a["Geom"]))
        print("Reset vs Geom paired",len(both),sum(a["seconds"]<b["seconds"] for a,b in both),
              median(a["seconds"]/b["seconds"] for a,b in both))
    for scale, group in grouped([r for r in rows if r["task"]=="probe"],"scale").items():
        ok=[r for r in group if r["status"]=="smooth"]
        print(scale,len(ok),"norm/step, error, gap, error/gap, newton",
              [median(f(r) for r in ok) for f in (lambda r:r["residual"]/r["step"],
              lambda r:r["error"],lambda r:r["gap"],lambda r:r["error"]/r["gap"],
              lambda r:r["counts"].get("newton",0))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    directory = ap.parse_args().folder
    data = [json.loads(line) for line in (directory/"raw.jsonl").read_text().splitlines()]
    verify(directory,data)
    summaries(data)
