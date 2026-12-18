"""Cross-check the smoothed subproblem using an unsmoothed residual solver in its effective metric."""
from experiments import np, json, argparse, Path, hashlib, frozen, Model
from audit import grouped
from followup import wdbc_loss, check_outer, Loss
from collections import Counter


def records(folder):
    return [json.loads(line) for line in (Path(folder) / "raw.jsonl").read_text().splitlines()]


def reference(H,h,g,star,dual,alpha):
    M = H.transformed(-alpha)
    v = -H.apply(g, True)
    test = Model(np.zeros_like(g),-M.apply(v),M,h,1e-11)
    z,u,status = test.solve("Direct")
    e = g + H.apply(z+alpha*u) + u
    E = H.length(e,True)
    b = alpha*H.length(u)
    step = H.length(z)
    displacement = H.length(z-star)
    # Complementarity at star removes the subtraction of two primal objectives.
    error = .5*displacement**2 + (h.value(z)-dual@z)
    theta = alpha*H.high/(1+alpha*H.high)
    return dict(status=status,E=E,b=b,step=step,theta=theta,error=error,
                gap=.5*H.length(g + H.apply(z) + u,True)**2,dist=displacement)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("--wdbc",type=Path,default=Path("../../experiments/data/wdbc.data"))
    args = parser.parse_args()
    a,b = records("formal"),records("followup")
    for name,checksum in json.loads(Path("followup/protocol.json").read_text())["hashes"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==checksum
    assert Counter(r["task"] for r in b)==dict(fresh=2160,replay=120,live=315,wdbc=147)
    for (family,seed),group in grouped([r for r in b if r["task"] in ["live","wdbc"]],"family","seed").items():
        p = wdbc_loss(args.wdbc,seed) if family=="WDBC" else Loss(family,group[0]["n"],seed)
        for row in group:
            check_outer(p,row)
            for item in row["history"]:
                if item.get("inner")=="pass":
                    assert item["last"]["residual"] <= .1 * item["last"]["step"]
                    assert item["descent_slack"] >= -1e-9
    rows = [r for r in a+b if r["task"] in ["frozen","fresh","replay"]]
    for key,group in grouped(rows,"seed","shape","n","family","sigma","method").items():
        assert len(group)==(1 if group[0]["task"]=="replay" else 3)
        assert len({(r["status"],r["residual"],r["step"]) for r in group})==1
    checks=[]
    for (family,n,shape,seed),cases in grouped(rows,"family","n","shape","seed").items():
        H,h,g,star,dual = frozen(family,n,shape,seed)
        meta = dict(family=family,n=n,shape=shape,seed=seed)
        for scale in [.5,.05,.005,.0005]:
            result=reference(H,h,g,star,dual,scale/H.high)
            checks.append(dict(meta,mode="path",scale=scale,**result))
            if scale==.5:
                first = result
        for case in cases:
            if case["method"] not in ("Reset","Wait") or case["rep"]!=0:
                continue
            assert len(case["events"])==1
            evt = case["events"][0]
            s = case["sigma"]
            second = reference(H,h,g,star,dual,evt["beta"])
            assert evt["lower"] <= H.length(star)+1e-10
            assert abs(evt["bias"]-first["b"]) <= first["theta"]*(evt["smooth"]+first["E"])+1e-9
            assert abs(evt["step"]-first["step"]) <= np.sqrt(1.5)*(evt["smooth"]+first["E"])+1e-9
            diff = abs(evt["bias"]-s*evt["step"]-first["b"]+s*first["step"])
            assert diff <= (first["theta"]+s)*(evt["smooth"]+first["E"])+1e-9
            failed = first["b"]-first["theta"]*first["E"] > s*(first["step"]+first["E"])
            passes = second["b"]+second["theta"]*second["E"] <= s*(second["step"]-second["E"])
            checks.append(dict(meta,mode="switch",method=case["method"],sigma=s,
                               first_excluded=bool(failed),second_accepted=bool(passes),
                               alpha=evt["beta"],budget=evt["target"],**second))
    with args.file.open("x",encoding="utf-8") as out:
        json.dump(checks,out,allow_nan=False)
    print(Counter((r["mode"],r["status"],r.get("first_excluded"),r.get("second_accepted")) for r in checks))


if __name__=="__main__":
    main()
