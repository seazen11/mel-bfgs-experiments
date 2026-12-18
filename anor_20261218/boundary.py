"""Post-hoc sensitivity at either side of the first-stage limiting relative residual."""
from ablation import Ablation, FAMILIES, frozen, np, inspect_result, grouped, json, argparse, Path, Counter

def solve(filename):
    refs = json.loads(Path("reference_checks.json").read_text())
    with filename.open("x",encoding="utf8") as out:
        for row in refs:
            if row["mode"]!="path" or row["scale"]!=.5:
                continue
            meta = {k:row[k] for k in ("family","n","shape","seed")}
            H,h,g,star,u=frozen(**meta)
            for factor in [.99,1.01]:
                sigma=factor*row["b"]/row["step"]
                assert abs(row["b"]-sigma*row["step"])>(row["theta"]+sigma)*row["E"]
                for policy in ["tested","ratio","budget"]:
                    m=Ablation(np.zeros_like(g),g,H,h,sigma,policy=policy)
                    z,v,status=m.solve("Wait")
                    audit=inspect_result(m,z,v,star,u)
                    assert (status=="pass") == (m.last["residual"] <= sigma*m.last["step"])
                    if factor>1:
                        assert all(e["reason"]!="excluded" for e in m.events)
                    print(json.dumps(dict(policy=policy,sigma=sigma,factor=factor,**meta,
                                         counts=m.count,events=m.events,status=status,
                                         **m.last,**audit),allow_nan=False),file=out)

def report(filename):
    data=list(map(json.loads,filename.read_text().splitlines()))
    assert len(data)==720
    for (k,),g in grouped(data,"factor").items():
        print(k)
        for (p,),q in grouped(g,"policy").items():
            print(p,Counter(r["status"] for r in q),sum(r["counts"].get("newton",0) for r in q),
                  sum(r['counts'].get('prox',0) for r in q),Counter(e["reason"] for r in q for e in r["events"]))
        cases=list(grouped(g,'n','shape','seed','family').values())
        print("differences",sum(a["counts"]!=b["counts"] for a,b,c in cases),
              "ratio switches avoided",sum(bool(b["events"]) and not a["events"] for a,b,c in cases))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if not args.report:
        solve(args.file)
    report(args.file)
