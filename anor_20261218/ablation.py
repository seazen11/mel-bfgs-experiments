"""Post-hoc decision ablation on the same generator and on tolerances near the transition."""
from experiments import Model, frozen, FAMILIES, np, math, inspect_result
from model import newton_solve
from audit import grouped
from collections import Counter
from pathlib import Path
import json, argparse, hashlib, inspect

class Ablation(Model):
    def __init__(self, *args, policy):
        super().__init__(*args)
        self.policy = policy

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
                if self.policy == "ratio" and ready:
                    switch = "ratio"
                elif self.policy == "tested" and ready and b - theta * E > self.sigma * (step + E):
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


def run(filename):
    old = json.loads(Path("followup/protocol.json").read_text())["hashes"]
    for name, value in old.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value
    # Apart from the trigger the two smooth solvers must coincide.
    left,right = inspect.getsource(Ablation.smooth),inspect.getsource(Model.smooth)
    simple = left.replace('if self.policy == "ratio" and ready:\n                    switch = "ratio"\n                elif self.policy == "tested" and ready and', 'if ready and')
    assert simple.strip() == right.strip()
    previous = [json.loads(l) for l in Path("followup/raw.jsonl").read_text().splitlines()]
    index = {(r["family"],r["n"],r["shape"],r["seed"],r["sigma"]):r for r in previous
             if r["task"]=="fresh" and r["method"]=="Wait" and r["rep"]==0}
    assert len(index)==120
    with filename.open("x",encoding="utf8") as out:
        for seed in range(30,35):
            for shape in (10,1000):
                for n in (256,2048):
                    for family in FAMILIES:
                        H,h,g,star,u = frozen(family,n,shape,seed)
                        for sigma in [1e-6,1e-3,.01,.03,.1,.3]:
                            key = family,n,shape,seed,sigma
                            for policy in ["tested","ratio","budget"]:
                                m = Ablation(np.zeros(n),g,H,h,sigma,policy=policy)
                                z,v,status = m.solve("Wait")
                                audit = inspect_result(m,z,v,star,u)
                                assert (status=="pass") == (m.last["residual"] <= sigma*m.last["step"])
                                if policy=="tested" and key in index:
                                    ref = index[key]
                                    assert status==ref["status"] and m.count==ref["counts"]
                                    assert m.events==ref["events"] and m.last["residual"]==ref["residual"]
                                print(json.dumps(dict(policy=policy,sigma=sigma,shape=shape,n=n,seed=seed,
                                                     family=family,counts=m.count,events=m.events,status=status,
                                                     **m.last,**audit),allow_nan=False), file=out)

def summary(filename):
    data=[json.loads(line) for line in filename.read_text().splitlines()]
    assert len(data)==1080
    for (sigma,),g in grouped(data,"sigma").items():
        print(sigma)
        for (policy,),f in grouped(g,"policy").items():
            assert len(f)==60
            print(policy,Counter(r["status"] for r in f),sum(r['counts'].get('newton',0) for r in f),
                  sum(r['counts'].get('prox',0) for r in f),Counter(e["reason"] for r in f for e in r["events"]))
        print('ratio triggers avoided',sum(bool(q[1]["events"]) and not q[0]["events"]
               for q in grouped(g,'n','shape','seed','family').values()))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if not args.report:
        run(args.file)
    summary(args.file)
