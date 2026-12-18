"""Post-diagnostic comparison: wait for a better graph pair before changing alpha."""
from experiments import Loss, Model, Penalty, frozen, inspect_result, run_outer, FAMILIES, np
from pathlib import Path
import argparse
import hashlib
import json
import time

CONTROLS = ["Direct", "Geom", "Reset", "Wait", "FBE", "APG"]
WDBC = "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"


def wdbc_loss(path, ratio):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WDBC
    raw = np.loadtxt(path, delimiter=",", dtype=str)
    X = raw[:, 2:].astype(float)
    X = (X - X.mean(0)) / X.std(0)
    problem = Loss.__new__(Loss)
    problem.n, problem.width, problem.mu, problem.family = 30, 1, .02, "l1"
    problem.A = X * np.where(raw[:, 1] == "M", 1., -1.)[:, None]
    problem.L = np.linalg.norm(X, 2)**2 / (4 * len(X)) + problem.mu
    problem.h = Penalty("l1", .5 * ratio * np.abs(problem.A.mean(0)).max())
    return problem


def check_outer(problem, row):
    x = np.asarray(row["x"])
    if problem.family == "orthant":
        d = x - problem.star
        assert min(x) >= 0
        assert .5*d @ problem.hv(d) - problem.dual @ d <= row["gap"]+1e-10
    else:
        a = problem.A @ x
        p = 1 / (1 + np.exp(a))
        v = -(problem.A.T @ p)/len(p)
        norms = np.linalg.norm(v.reshape(-1,problem.width), axis=1)
        entropy = np.mean(np.logaddexp(0,-a) + a*p)
        gap = problem.value(x) + problem.h.value(x) - entropy
        gap += .5 * np.sum(np.maximum(norms-problem.h.weight,0.)**2) / problem.mu
        assert abs(gap-row["gap"]) <= 1e-10
    assert (row["status"]=="pass") == (row["gap"]<=1e-7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wdbc",type=Path,default=Path("../../experiments/data/wdbc.data"))
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False)
    protocol = dict(seeds=list(range(30,35)), prior=list(range(10,15)), outer=list(range(40,45)),
                    ratios=[.02,.1,.5], wdbc=WDBC, methods=CONTROLS, start=time.time(),
                    hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                            for name in ["model.py","experiments.py","followup.py"]})
    (args.folder/"protocol.json").write_text(json.dumps(protocol,indent=2))
    with (args.folder/"raw.jsonl").open("x", encoding="utf8") as out:
        def save(row):
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
        order = 0
        for seed in protocol["prior"] + protocol["seeds"]:
            for shape in [10,1000]:
                for n in [256,2048]:
                    for family in FAMILIES:
                        H,h,g,star,u = frozen(family,n,shape,seed)
                        for sigma in [1e-3,1e-6]:
                            methods = ["Wait"] if seed < 30 else CONTROLS
                            for rep in range(1 if seed<30 else 3):
                                i = (order+2*rep) % len(methods)
                                for method in methods[i:]+methods[:i]:
                                    start = time.perf_counter()
                                    model = Model(np.zeros(n),g,H,h,sigma)
                                    z,dual,status = model.solve(method)
                                    elapsed = time.perf_counter()-start
                                    audit = inspect_result(model,z,dual,star,u)
                                    assert (status=="pass") == (model.last["residual"] <= sigma*model.last["step"])
                                    for e in model.events:
                                        if method=="Wait" and e["reason"]=="excluded":
                                            assert e["smooth"] <= .1 * e["bias"]
                                    save(dict(task="replay" if seed<30 else "fresh", family=family,
                                              method=method,seed=seed,n=n,shape=shape,sigma=sigma,
                                              rep=rep,seconds=elapsed,counts=model.count,status=status,
                                              events=model.events,**model.last,**audit))
                            order += 1
        print("Paired model comparison completed",flush=True)
        methods = CONTROLS + ["R-FISTA"]
        cases = [(f,s) for s in protocol["outer"] for f in FAMILIES]
        cases += [("WDBC",value) for value in protocol["ratios"]]
        for family, seed in cases:
            public = family=="WDBC"
            if public:
                problem = wdbc_loss(args.wdbc,seed)
            else:
                problem = Loss(family,2048 if family=="orthant" else 512,seed)
            for rep in range(7 if public else 3):
                i = (order+3*rep) % len(methods)
                for method in methods[i:]+methods[:i]:
                    result = run_outer(problem,method,.1)
                    check_outer(problem,result)
                    save(dict(result,task="wdbc" if public else "live",family=family,seed=seed,
                              n=problem.n,method=method,rep=rep))
            order += 1
    print("Follow-up complete",flush=True)


if __name__ == "__main__":
    main()
