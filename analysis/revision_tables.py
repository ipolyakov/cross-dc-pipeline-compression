#!/usr/bin/env python3
"""Recompute revision tables from publication-safe measured extracts (CPU only)."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "revision_20261212"
RATES = ("off", "1gbit", "500mbit", "200mbit", "100mbit")
CODECS = ("none", "fp8", "int8", "nvfp4")
HOSTS = ("rank0", "rank1")
PUBLISHED = {"off": 4303.1, "100mbit": 5880.9}
WINDOW_RE = re.compile(r"^\s*iteration\s+(\d+)/\s*200\s*\|.*?elapsed time per iteration \(ms\):\s*([\d.]+).*?number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)", re.M)

def need(ok, message):
    if not ok:
        raise ValueError(str(message))

def read_json(path):
    return json.loads(path.read_text())

def cell_id(session, delay, rate, fwd, bwd, image):
    return f"S{session}-{delay}-{rate}-{fwd}-{bwd}" + ("-new" if image == "new" else "")

def group_keys():
    return ([(d, r, c, c, "old") for d in (0,30) for r in RATES for c in CODECS]
            + [(0,r,"nvfp4","nvfp4sr","new") for r in RATES]
            + [(0,"100mbit","nvfp4","nvfp4","new")]
            + [(30,r,"nvfp4","nvfp4sr","new") for r in RATES]
            + [(30,r,"nvfp4","nvfp4","new") for r in ("off","100mbit")])

def expected_keys(future=False):
    return {cell_id(s,*k) for s in (1,2) for k in group_keys()
            if (k[0] == 30 and k[4] == "new") == future}

def verify_qdisc(lines, delay, rate):
    need(isinstance(lines,list) and lines and all(re.fullmatch(r"qdisc [\w\s:.,%/+*-]+",x) for x in lines),
         "Unexpected qdisc syntax")
    text = "\n".join(lines)
    if delay:
        need(re.search(r"(?m)^qdisc netem\s+1:\s+root\b.*\bdelay\s+30(?:\.0+)?ms\b",text), text)
    else:
        need(not re.search(r"(?m)^qdisc netem\b",text), text)
    if rate == "off":
        need(not re.search(r"(?m)^qdisc tbf\b",text), text)
    else:
        m = re.search(r"(?m)^qdisc tbf\s+\S+\s+" + (r"parent\s+1:1" if delay else r"root") +
                      r"\b.*\brate\s+([\d.]+)\s*([kmg])bit",text,re.I)
        unit = {"k":1e3,"m":1e6,"g":1e9}
        v = re.fullmatch(r"(\d+)([kmg])bit",rate)
        need(m and v and abs(float(m[1])*unit[m[2].lower()]-int(v[1])*unit[v[2]])<1e3,text)

def check_cell(row):
    s,d,r,f,b,img = (row[k] for k in ("session","delay_ms_per_host","rate","forward","backward","image"))
    need(row["id"] == cell_id(s,d,r,f,b,img),"cell id mismatch")
    w = row["windows_ms"]
    need(len(w)==20 and all(math.isfinite(x) and x>0 for x in w),row["id"])
    need(row["skipped"]==[0]*20 and row["nan"]==[0]*20,row["id"]+" nonclean run")
    need(set(row["qdisc"])=={"rank0","rank1"},"rank qdisc missing")
    for q in row["qdisc"].values():
        verify_qdisc(q,d,r)
    return st.median(w[5:]),min(w[5:]),max(w[5:]),100*(max(w[5:])-min(w[5:]))/st.median(w[5:])

def shaped(path, host):
    lines = path.read_text(errors="replace").splitlines()
    prefix = "TC_QDISC "+host+" "
    k = next((i for i,l in enumerate(lines) if l.startswith(prefix)),None)
    need(k is not None and any(l.startswith("JOB_EXIT 0 ") for l in lines),path)
    out = [lines[k][len(prefix):].strip()]
    for line in lines[k+1:]:
        if not line.startswith("qdisc "):
            break
        out.append(line.strip())
    return out

def blob_hash(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()

def import_sr30(shared, dest, complete):
    if complete:
        need(all((shared/("complete-"+h+".json")).is_file() for h in HOSTS),
             "Both sweep completion markers are required")
    paths = sorted(shared.glob("SR30-*_metrics.json"))
    need(paths,"No completed metrics in "+str(shared))
    pending = {}
    for p in paths:
        m = read_json(p)
        s,r,b = m["session"],m["rate"],m["backward"]
        key=cell_id(s,30,r,"nvfp4",b,"new")
        need(key in expected_keys(True) and key not in pending,"Unexpected/duplicate cell "+key)
        ident=m["id"]
        need(re.fullmatch(r"SR30-[a-z0-9-]+-S[12]-30-[a-z0-9]+-nvfp4-(?:nvfp4|nvfp4sr)-new",ident)
             and ident.endswith("-"+key),ident)
        source=m["source"]
        need(source=="expert-sweep-"+ident.lower()+".output","Unexpected source name")
        logs=[shared/(ident+"_"+h+".txt") for h in HOSTS]
        need(all(read_json(shared/(ident+"."+h+".json"))["rc"]==0 and
                 (shared/(ident+"."+h+".clean")).is_file() for h in HOSTS),ident+" not clean")
        raw=shared/source
        vals=WINDOW_RE.findall(raw.read_text(errors="replace"))
        need([int(v[0]) for v in vals]==list(range(10,201,10)),ident+" missing/duplicate windows")
        row=dict(id=key,session=s,delay_ms_per_host=30,rate=r,forward="nvfp4",backward=b,image="new",
                 windows_ms=[float(v[1]) for v in vals],skipped=[int(v[2]) for v in vals],
                 nan=[int(v[3]) for v in vals],qdisc={"rank"+str(i):shaped(p,h) for i,(p,h) in enumerate(zip(logs,HOSTS))},
                 source_git_blob={"rank"+str(i):blob_hash(p) for i,p in enumerate(logs)},
                 source_output_git_blob=blob_hash(raw))
        stats=check_cell(row)
        need(row["windows_ms"]==m["all20_window_means_ms"] and abs(stats[0]-m["median_ms"])<1e-9
             and abs(stats[3]-m["range_pct"])<1e-9,ident+" launcher metric mismatch")
        pending[key]=row
    if complete:
        need(set(pending)==expected_keys(True),"Expected 14 clean cells")
    dest.mkdir(parents=True,exist_ok=True)
    for k,row in pending.items():
        p=dest/(k+".json")
        text=json.dumps(row,indent=2)+"\n"
        if p.exists():
            need(read_json(p)==row,"Refusing to overwrite different data: "+str(p))
        else:
            p.write_text(text)
    return len(pending)

def write_csv(path, rows):
    need(rows,"Empty table")
    path.parent.mkdir(parents=True,exist_ok=True)
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k:format(v,".9g") if isinstance(v,float) else v for k,v in r.items()})
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(buf.getvalue())
    tmp.replace(path)

def sweep(root,out,complete):
    p=root/"results/sweep"/REV
    data={}
    stats={}
    for path in sorted((p/"cells").glob("*.json")):
        r=read_json(path); k=r["id"]
        need(k not in data and path.stem==k,"Duplicate or renamed cell")
        data[k]=r; stats[k]=check_cell(r)
    old,future=expected_keys(),expected_keys(True)
    need(old<=set(data)<=old|future,"Unexpected or missing historical sweep cells")
    if complete:
        need(set(data)==old|future,"New sweep incomplete")
    # Independent cross-check against original S_table repeat columns (not its three-run median).
    old_summary=(p/"historical_and_s1s2_summary.txt").read_text().splitlines()
    covered=set()
    for line in old_summary[1:]:
        if not line.strip(): continue
        d,r,f,b,img,orig,s1,s2,*_=line.split()
        for s,v in [(1,s1),(2,s2)]:
            k=cell_id(s,int(d),r,f,b,img)
            need(k in old and abs(stats[k][0]-float(v))<0.051,"S_table mismatch "+k)
            covered.add(k)
    need(covered==old,"S_table does not cover all 92 historical cells")
    runs=[]
    for k,r in sorted(data.items()):
        m,lo,hi,span=stats[k]
        runs.append(dict(id=k,session=r["session"],delay_ms_per_host=r["delay_ms_per_host"],
                         rate=r["rate"],forward=r["forward"],backward=r["backward"],image=r["image"],
                         median_ms=m,min_ms=lo,max_ms=hi,range_pct=span,
                         qdisc_rank0=" | ".join(r["qdisc"]["rank0"]),qdisc_rank1=" | ".join(r["qdisc"]["rank1"])))
    groups=[]
    for key in group_keys():
        d,r,f,b,img=key
        a,c=(stats.get(cell_id(s,*key)) for s in (1,2))
        avg=(a[0]+c[0])/2 if a and c else None
        ref=PUBLISHED[r] if d==30 and img=="new" and b=="nvfp4" else None
        delta=lambda x: None if x is None or ref is None else x-ref
        pct=lambda x: None if delta(x) is None else 100*delta(x)/ref
        groups.append(dict(delay_ms_per_host=d,rate=r,forward=f,backward=b,image=img,
                           status="complete" if a and c else "pending",
                           s1_median_ms=a[0] if a else None,s2_median_ms=c[0] if c else None,
                           mean_of_session_medians_ms=avg,s1_range_pct=a[3] if a else None,
                           s2_range_pct=c[3] if c else None,published_control_ms=ref,
                           s1_delta_ms=delta(a[0] if a else None),s2_delta_ms=delta(c[0] if c else None),
                           mean_delta_ms=delta(avg),mean_delta_pct=pct(avg)))
    write_csv(out/"revision_sweep_runs.csv",runs)
    write_csv(out/"revision_sweep.csv",groups)
    print("DEV sweep:",len(data),"of",len(old|future),"cells;",
          len(set(data)&future),"of 14 new latency-30 cells")
    return len(data)

def eval_values(path):
    rows=list(csv.DictReader(l for l in path.read_text().splitlines() if not l.startswith("#")))
    need(len(rows)==1280,path)
    need([(r["split"],int(r["iteration"])) for r in rows]==
         [(s,i) for s in ("validation","test") for i in range(1,641)],path)
    vals=[float(r["loss"]) for r in rows]
    need(all(math.isfinite(x) for x in vals),path)
    return {"validation":vals[:640],"test":vals[640:]}

def evaluate(root,out):
    p=root/"results/reeval"/REV
    data={f.stem:eval_values(f) for f in sorted(p.glob("*.csv"))}
    seeds=("1234","2","3456")
    primary={(c,s):(f"{c}-{s}-rerun" if (c,s)==("fp8","2") else f"{c}-{s}")
             for c in ("baseline","fp8","int8","nvfp4","nvfp4sr") for s in seeds}
    extras={"mixed-1234","u8h-1234","fp8-fwd-1234","fp8-bwd-1234","fp8-2-historical"}
    need(set(data)==set(primary.values())|extras,"Unexpected/missing evaluation run")
    rows=[]
    gaps={}
    for label,vals in sorted(data.items()):
        s="2" if label.startswith("fp8-2-") else label.rsplit("-",1)[-1]
        base=data["baseline-"+s]
        for split,x in vals.items():
            b=base[split]; delta=[a-v for a,v in zip(x,b)]
            avg=st.mean(x); gap=st.mean(delta); se=st.stdev(delta)/math.sqrt(len(delta))
            rows.append(dict(run=label,seed=s,split=split,n_eval_iterations=len(x),
                             loss=avg,ppl=math.exp(avg),iteration_se_naive=st.stdev(x)/math.sqrt(len(x)),
                             baseline_gap=gap,paired_iteration_se_naive=se,
                             ci95_naive_low=gap-1.96*se,ci95_naive_high=gap+1.96*se))
            gaps[label,split]=gap
    seedrows=[]
    for c in ("fp8","int8","nvfp4","nvfp4sr"):
        for split in ("validation","test"):
            a=[gaps[primary[c,s],split] for s in seeds]; m=st.mean(a); sd=st.stdev(a); t=4.3026527299*sd/math.sqrt(3)
            seedrows.append(dict(codec=c,split=split,gap_seed1234=a[0],gap_seed2=a[1],
                                 gap_seed3456=a[2],mean_gap=m,sample_sd=sd,ci95_t_low=m-t,ci95_t_high=m+t))
    write_csv(out/"revision_eval.csv",rows)
    write_csv(out/"revision_seed_gaps.csv",seedrows)
    print("Re-evaluation:",len(data),"runs; 640 recorded batches per split.")
    print("SE fields are descriptive naive iteration-based estimates; test independence is not asserted.")

def shape(root,out):
    p=root/"results/shape_check"/REV
    expected={}
    for l in (p/"reference_summary.txt").read_text().splitlines()[1:]:
        if l.strip():
            k,*v=l.split()
            expected[k]=[float(x) for x in v]
    rows=[]
    for k,ref in expected.items():
        f=p/k/"windows.csv"
        a=list(csv.DictReader(l for l in f.read_text().splitlines() if not l.startswith("#")))
        need([int(x["iteration"]) for x in a]==list(range(10,201,10)),f)
        need(all(int(x["skipped"])==int(x["nan"])==0 for x in a),f)
        v=st.median(float(x["elapsed_ms"]) for x in a[5:])
        need(abs(v-ref[0])<0.051,"Shape summary mismatch "+k)
        rows.append(dict(case=k,asymmetric_ms=v,historical_ms=ref[1],s1_symmetric_ms=ref[2]))
    need(len(rows)==4,"Expected 4 shape checks")
    write_csv(out/"revision_shape.csv",rows)
    print("Separate asymmetric shape checks:",len(rows))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path)
    p.add_argument("--import-sr30",type=Path,help="Import finished cells from the private shared sweep directory")
    p.add_argument("--require-complete",action="store_true",help="Reject missing new sweep cells")
    p.add_argument("--sweep-only",action="store_true")
    a=p.parse_args(argv); root=a.root.resolve()
    out=a.out or root/"results/tables"
    if a.import_sr30:
        print("Imported",import_sr30(a.import_sr30,root/"results/sweep"/REV/"cells",a.require_complete),"measured cells")
    sweep(root,out,a.require_complete)
    if not a.sweep_only:
        evaluate(root,out); shape(root,out)
    print("Tables:",out)

if __name__=="__main__":
    main()
