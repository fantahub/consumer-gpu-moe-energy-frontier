"""Offline numerical appendix for the single-GPU study, report 2.0.0.

Run python -I -B reproduce.py with ENVIRONMENT_LOCK.json next to this file.
Python 3.11+ standard library only. We start from recorded grades and device
readings. No model, program answers, grader, network or GPU is required.
"""
import hashlib
import json
from itertools import pairwise
from math import comb, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median

ARMS = ("B0", "M1", "D6", "S8", "C8")
ROUNDS = range(1, 6)
LOCK_SHA256 = "a34f3d47376da5b9c143a7609293aa8b8199f541d3734ab2ee4143596ed1cc6c"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compare(actual, expected, location):
    """Check selected numerical results against frozen results before printing."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value, f"{location}.{key}")
    elif isinstance(expected, list):
        for i, (v, ref) in enumerate(zip(actual, expected, strict=True)):
            compare(v, ref, f"{location}[{i}]")
    else:
        ok = isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10) if isinstance(expected, float) else actual == expected
        require(ok, f"{location} calculated {actual}, expected {expected}")


def settings(data):
    require(data["schema"] == "moe-replay-1" and data["report_version"] == "2.0.0", "Unsupported input schema")
    require(data["excluded"] == [{"a":"S8", "b":3, "reason":"foreign GPU client"}], "Exclusion")
    require(data["schedule"][2][0] == "S8", "Restart order")
    config = data["configuration"]
    require(config["cap_w"] == 249.6 and config["scored_cache_hits"] == 0, "Capture settings")
    launches = [(b, a) for b, order in enumerate(data["schedule"], 1) for a in order]
    preflight = data["preflight"]
    require([(p["b"], p["a"]) for p in preflight] == launches, "Preflight coverage")
    for i, p in enumerate(preflight):
        require(0 <= p["utilization_pct"] <= 100 and 0 < p["gate_temp_c"] <= config["max_gpu_temp_c"]
                and 0 <= p["active_cpu_threads"] <= config["max_idle_cpu_threads"], "Entry gate")
        for w in data["windows"][2*i:2*i+2]:
            cap = config[w["s"] + "_max_tokens"]
            require(w["pre"] == p["utilization_pct"], "Utilization mismatch")
            require(all(row[1] <= cap and (not row[3] or row[1] == cap) for row in w["values"]),
                    "Completion limit")
    actual = {}
    for arm in ARMS:
        args = data["commands"][arm]
        def option(flag, default="0"):
            return args[args.index(flag)+1] if flag in args else default
        require(option("--parallel") == "4" and option("-c") == "32768"
                and option("--poll") == "0" and option("--cache-reuse") == "256",
                "Scored command")
        actual[arm] = (option("--spec-type", "off"), int(option("--spec-draft-n-max")),
                       int(option("-ncmoe")), int(option("--moe-cache-mib")))
    require(actual == {"B0": ("off", 0, 0, 0), "M1": ("draft-mtp,ngram-mod", 2, 0, 0),
                       "D6": ("draft-dflash2,ngram-mod", 4, 0, 0),
                       "S8": ("draft-dflash2,ngram-mod", 4, 8, 0),
                       "C8": ("draft-dflash2,ngram-mod", 4, 8, 2048)}, "Arm definition")
    return actual


# Each response is [pass, completion tokens, duration ns, at limit, strict math pass].
# Endpoints are [ns, GPU mJ, system CPU ticks, idle CPU ticks], rebased per window.
# One CPU tick is 100 ns. Estimated host energy uses a 35 W floor and 135 W span.
def derive(w):
    n=200 if w["s"]=="math" else 164
    rows=w["values"]
    require(len(rows)==n and all(type(ok)==type(stop)==bool and type(k)==int and k>0 and ns>0
             and ((type(strict)==bool) if n==200 else strict is None) for ok,k,ns,stop,strict in rows),"Invalid responses")
    ns,mj,tot,idle=[b-a for a,b in zip(w["start"],w["end"],strict=True)]
    require(ns>0 and mj>0 and tot>=idle>=0 and 0<w["peak"]<=24576,"Meter endpoints")
    t=ns/1e9
    gpu=mj/1000
    host=35*t + 135*min(t,(tot-idle)*1e-7/16)
    return dict(sec=t,gpu=gpu,est=gpu+host,peak=w["peak"],count=n,passed=sum(r[0] for r in rows),
                tokens=sum(r[1] for r in rows),clipped=sum(r[3] for r in rows),
                strict=sum(r[4] is True for r in rows))


def pool(wins):
    d={k:sum(w[k] for w in wins) for k in ("sec","gpu","est","count","passed","tokens","clipped","strict")}
    d.update(peak=max(w["peak"] for w in wins),rate=d["tokens"]/d["sec"],gpu_eff=d["passed"]*1000/d["gpu"],
             est_eff=d["passed"]*1000/d["est"],host=(d["est"]-d["gpu"])/d["sec"])
    return d


def change(base,alt):
    require(base["count"]==alt["count"],"Unequal workloads")
    return dict(rate=100*(alt["rate"]/base["rate"]-1),saved=100*(1-alt["gpu"]/base["gpu"]),
                time=100*(1-alt["sec"]/base["sec"]),est=100*(1-alt["est"]/base["est"]),
                memory=base["peak"]-alt["peak"],slope=base["sec"]/alt["sec"],
                offset=(base["gpu"]-alt["gpu"])/alt["sec"])


def score_pair(base,alt):
    n=len(base)
    require(n==len(alt)==364,"Pair coverage")
    b=sum(x and not y for x,y in zip(base,alt))
    c=sum(y and not x for x,y in zip(base,alt))
    z=1.959963984540054
    def wilson(k):
        center=(k+z*z/2)/(n+z*z)
        half=z*sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
        return [100*(center-half),100*(center+half)]
    delta=(c-b)/n
    h=z*sqrt(((b+c)/n-delta**2)/n)
    return dict(losses=b,gains=c,pp=100*delta,limits=[100*(delta-h),100*(delta+h)],
                exact=min(1,2*sum(comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c)),
                base_wilson=wilson(sum(base)),arm_wilson=wilson(sum(alt)))


def calculate(data):
    order=data["schedule"]
    require(len(order)==5 and all(sorted(row)==sorted(ARMS) for row in order)
            and all(set(col)==set(ARMS) for col in zip(*order)),"Unbalanced schedule")
    obs=data["windows"]
    suites=("math","code")
    require([(v["b"],v["a"],v["s"]) for v in obs]==[(b,a,s) for b,row in enumerate(order,1)
            for a in row for s in suites],"Missing or duplicate window")
    w={(v["b"],v["a"],v["s"]):derive(v) for v in obs}
    ids=list(range(1,6))
    def group(blocks,splits=suites):
        return {a:pool([w[i,a,s] for i in blocks for s in splits]) for a in ARMS}
    def delta(g):
        return change(g["B0"],g["D6"])
    all_arms=group(ids)
    blocks=[group([i]) for i in ids]
    outcomes={(v["b"],v["a"],v["s"][0]+str(i)):r[0] for v in obs for i,r in enumerate(v["values"])}
    indices=[s[0]+str(i) for s,n in (("math",200),("code",164)) for i in range(n)]
    expected={(b,a,k) for b in ids for k in indices if outcomes[b,"B0",k]!=outcomes[b,"D6",k] for a in ("B0","D6")}
    repeats=data["repeats"]
    require(len(repeats)==len(expected) and {(b,a,k) for b,a,k,_,_ in repeats}==expected and
            all(outcomes[b,a,k]==passed and exact for b,a,k,passed,exact in repeats),"Discordant repeat mismatch")
    def vector(b,a):
        return [outcomes[b,a,k] for k in indices]
    def arm_detail(a):
        latencies=sorted(r[2]/1e9 for v in obs if v["a"]==a for r in v["values"])
        return dict(changes=sum(len({outcomes[b,a,k] for b in ids})>1 for k in indices),
                    median=median(latencies),p95=latencies[(len(latencies)*95+99)//100-1],
                    before=[v["pre"] for v in obs if v["a"]==a and v["s"]=="math"],
                    pairs=[score_pair(vector(b,"B0"),vector(b,a)) for b in ids])
    stream={}
    for a in ("B0","D6"):
        rows=data["stream"][a]
        require(len(rows)==10 and all(r["first"]==("disabled" if i%2 else "prime")
                and type(r["target_ok"])==bool and 0<r["cached"]<r["total"] and r["delay_ns"]>0
                and min(r["reuse"],r["control"])>0 for i,r in enumerate(rows)),"Changed probe")
        costs=[r["delay_ns"]/1e6+r["reuse"]-r["control"] for r in rows if r["prime_cache"]==0]
        require(costs,"No cold preparation requests")
        stream[a]={k:median(r[k] for r in rows) for k in
                   ("control","reuse","prompt_control","prompt_reuse","prime_ms")}
        stream[a].update(cold=len(costs),slower=sum(t>0 for t in costs),faster=sum(r["reuse"]<r["control"] for r in rows),
                  both_ok=sum(r["target_ok"] for r in rows),paired=median(r["control"]-r["reuse"] for r in rows),
                  extra=median(costs),extra_range=[min(costs),max(costs)],prime_exact=sum(r["prime_exact"] for r in rows),
                  min_cached=min(r["cached"] for r in rows),max_cached=max(r["cached"] for r in rows),
                  remaining=sorted(set(r["total"]-r["cached"] for r in rows)))
    return dict(totals=all_arms,blocks=blocks,detail={a:arm_detail(a) for a in ARMS},stream=stream,
         compare={a:change(all_arms["B0"],all_arms[a]) for a in ARMS},
         paired=[delta(block) for block in blocks],
         sensitivity=[delta(group([j for j in ids if j!=i])) for i in ids],
         distinct_discordant=len({k for _,_,k in expected}),rechecked=len(repeats),
         by_suite={s:group(ids,[s]) for s in suites},clipped=sum(t["clipped"] for t in all_arms.values()))


def integrate(samples):
    require(len(samples)>1,"Insufficient samples")
    left=right=0.0
    for a,b in pairwise(samples):
        dt=(b["timestamp_ns"]-a["timestamp_ns"])/1e9
        require(dt>0 and b["energy_mj"]>=a["energy_mj"] and min(a["power_w"],b["power_w"])>0,"Counters")
        left+=dt*a["power_w"]
        right+=dt*b["power_w"]
    counter=(samples[-1]["energy_mj"]-samples[0]["energy_mj"])/1000
    require(counter>0,"No change in energy counter")
    trap=(left+right)/2
    return {"seconds":(samples[-1]["timestamp_ns"]-samples[0]["timestamp_ns"])/1e9,
            "counter_j":counter,"sampled_j":trap,"left_j":left,"right_j":right,
            "excess_pct":100*(trap/counter-1)}


def combine(rows):
    d={key:sum(w["energy"][key] for w in rows)
       for key in ("seconds","counter_j","sampled_j","left_j","right_j")}
    require(d["seconds"]>0,"No windows")
    for k in ("counter","sampled"):
        d[k+"_avg_w"]=d[k+"_j"]/d["seconds"]
        d[k+"_mean_round_kj"]=d[k+"_j"]/1000/len({w["block"] for w in rows})
    return d


def contrast(a,b):
    return {k+"_saved_pct":100*(1-b[k+"_j"]/a[k+"_j"]) for k in ("counter","sampled","left","right")}



def telemetry(data):
    windows = []
    for w in data["windows"]:
        points = w["samples"]
        require(len(points) > 122 and w["start"] == [0, 0, 0, 0], "Invalid window")
        require(points[0][0] == points[0][2] == 0 and [points[-1][0], points[-1][2]] == w["end"][:2],
                "Trace endpoints")
        require(max(p[3] for p in points) == w["peak"] and all(
            type(ns) == type(mj) == int and isfinite(watts) and 0 < mib <= 24576
            for ns, watts, mj, mib in points), "Device samples")
        s = [dict(timestamp_ns=ns, power_w=watts, energy_mj=mj) for ns, watts, mj, _ in points]
        # The interior comparison excludes 60 readings from both ends of each
        # trace. Only the untrimmed samples cover the full workload.
        windows.append(dict(arm=w["a"], block=w["b"], suite=w["s"], samples=len(s),
                            energy=integrate(s), trimmed_excess_pct=integrate(s[60:-60])["excess_pct"]))

    def totals(rows):
        return {a: combine([r for r in rows if r["arm"] == a]) for a in ARMS}

    def paired(rows):
        d = totals(rows)
        return contrast(d["B0"], d["D6"])

    def extent(numbers):
        return [min(numbers), median(numbers), max(numbers)]

    return dict(reading_count=sum(r["samples"] for r in windows),
                gap_pct_min_median_max=extent([r["energy"]["excess_pct"] for r in windows]),
                interior_gap_pct_min_median_max=extent([r["trimmed_excess_pct"] for r in windows]),
                by_arm=totals(windows), paired=paired(windows),
                rounds=[paired([r for r in windows if r["block"] == i]) for i in ROUNDS],
                by_suite={s:paired([r for r in windows if r["suite"] == s]) for s in ("math", "code")})


def break_even(power, key, arm):
    b, other = power["by_arm"]["B0"], power["by_arm"][arm]
    return (b[key] - other[key] + 60*b["seconds"]) / other["seconds"]


def verify(data):
    arms = settings(data)
    results = calculate(data)
    power = telemetry(data)
    compare(results, SCORES, "scored windows")
    compare(power, DEVICE, "device energy")
    for a, t in results["totals"].items():
        p = power["by_arm"][a]
        require(isclose(t["gpu"], p["counter_j"]) and isclose(t["sec"], p["seconds"]),
                "Endpoint and trace totals")
    require(all(row["rate"] > 0 and row["saved"] > 0 for row in results["paired"])
            and all(row["sampled_saved_pct"] > 0 for row in power["rounds"]), "Paired directions")
    require(sum(x["count"] for x in results["totals"].values()) == 9100, "Score coverage")
    require(all((row["first"] == "prime") == (row["prime_cache"] == 0)
                for rows in data["stream"].values() for row in rows), "Cold prefix order")
    for key, targets in [("counter_j", [95.73, 39.20]), ("sampled_j", [98.62, 37.63])]:
        require([round(break_even(power, key, a), 2) for a in ("D6","C8")] == targets,
                "Break-even host watts")
    return arms, results, power


def report(data, arms, r, p):
    t, blocks, details = r["totals"], r["blocks"], r["detail"]
    print("Recorded grades and measurements only. No model inference or regrading.")
    print("\nTable 1    arm  requested path  draft limit  host layers  requested expert cache MiB")
    for a in ARMS:
        print(a, *arms[a])
    print("\nFigure 1 and Table 3    Pooled rates, seconds and passes per kJ. Mean energy per round.")
    print("Arm  tokens    seconds    tok/s   GPU kJ   est kJ   pass/GPU   pass/est   peak MiB")
    for a in ARMS:
        x = t[a]
        print(f"{a} {x['tokens']:8} {x['sec']:10.3f} {x['rate']:8.2f} {x['gpu']/5000:8.3f}"
              f" {x['est']/5000:8.3f} {x['gpu_eff']:10.3f} {x['est_eff']:10.3f} {x['peak']:10.1f}")
    print("Estimated total = device counter plus CPU-time host model.")
    d = r["compare"]["D6"]
    print(f"D6 vs B0    {d['rate']:+.2f}% throughput, {d['time']:.2f}% less time,"
          f" {d['saved']:.4f}% less counter energy, {d['est']:.2f}% lower estimated total.")
    print(f"D6 scored seconds per round {t['D6']['sec']/5:.1f},"
          f" saved {(t['B0']['sec']-t['D6']['sec'])/5:.1f}.")
    print("\nTable 2    B0 tok/s  D6 tok/s  gain %   B0 kJ   D6 kJ   saved %   integrated saved %")
    for i, (g, q, pt) in enumerate(zip(blocks, r["paired"], p["rounds"], strict=True), 1):
        print(f"Round {i} {g['B0']['rate']:10.2f} {g['D6']['rate']:9.2f} {q['rate']:7.2f}"
              f" {g['B0']['gpu']/1000:7.3f} {g['D6']['gpu']/1000:7.3f}"
              f" {q['saved']:9.2f} {pt['sampled_saved_pct']:13.4f}")
    for key, label in (("rate", "rate gain"), ("saved", "energy saved")):
        estimates = [x[key] for x in r["sensitivity"]]
        print(f"Leave one round out, {label} (%)    {min(estimates):.2f} to {max(estimates):.2f}")
    mem = [b["B0"]["peak"]-b["C8"]["peak"] for b in blocks]
    print(f"C8 peak reduction {min(mem):.1f} to {max(mem):.1f} MiB,"
          f" throughput change {r['compare']['C8']['rate']:+.2f}%.")
    print("\nTable 4    9,100 attempts, 364 reused tasks. Individual client latencies in seconds.")
    print("Arm  math/1000  code/820  pass/1820  at limit  varied  strict math  median    p95")
    for a in ARMS:
        x, z = t[a], details[a]
        print(f"{a} {r['by_suite']['math'][a]['passed']:9} {r['by_suite']['code'][a]['passed']:9}"
              f" {x['passed']:10} {x['clipped']:9} {z['changes']:7} {x['strict']:12}"
              f" {z['median']:7.2f} {z['p95']:6.2f}")
    print("\nTable 5    B0  D6 gains losses  change pp   paired Wald 95% pp   exact McNemar p")
    scores = details["D6"]["pairs"]
    for i, (g, q) in enumerate(zip(blocks, scores, strict=True), 1):
        lo, hi = q["limits"]
        print(f"Round {i}   {g['B0']['passed']} {g['D6']['passed']} {q['gains']:4} {q['losses']:6}"
              f" {q['pp']:+10.2f} {lo:+10.2f} to {hi:+5.2f} {q['exact']:13.4f}")
    print(f"Gains {sum(x['gains'] for x in scores)}, losses {sum(x['losses'] for x in scores)},"
          f" distinct discordant items {r['distinct_discordant']}, repeated grades {r['rechecked']}.")
    print("\nFigure 2 and Table 6    Median time to first visible text and paired differences, ms")
    for a, x in r["stream"].items():
        lo, hi = x["extra_range"]
        print(f"{a} direct {x['control']:.2f}, ready {x['reuse']:.2f},"
              f" paired saving {x['paired']:.1f}, faster {x['faster']}/10.")
        print(f"   Fresh preparation slower {x['slower']}/{x['cold']},"
              f" extra {x['extra']:+.1f} ({lo:.1f} to {hi:.1f}).")
        print(f"   Cached {x['min_cached']} to {x['max_cached']}, newly evaluated {x['remaining']},"
              f" exact targets {2*x['both_ok']}/20, exact preparations {x['prime_exact']}/10.")
    print(f"\nTable 7    {p['reading_count']:,} samples in {len(data['windows'])} windows.")
    print("Arm  counter kJ/round  integrated kJ/round  counter W  integrated W")
    for a in ARMS:
        x = p["by_arm"][a]
        print(f"{a} {x['counter_mean_round_kj']:16.3f} {x['sampled_mean_round_kj']:20.3f}"
              f" {x['counter_avg_w']:11.2f} {x['sampled_avg_w']:13.2f}")
    for label, key in (("Counter", "counter"), ("Integrated", "sampled")):
        watts = key + "_avg_w"
        drop = 100*(1-p["by_arm"]["D6"][watts]/p["by_arm"]["B0"][watts])
        print(f"{label} mean power reduction {drop:.3f}%. With 60 W for B0, break-even host W " +
              ", ".join(f"{a} {break_even(p, key+'_j', a):.2f}" for a in ("D6","C8")))
    for prefix, label in (("", "Full"), ("interior_", "Trim 60 readings per edge")):
        lo, mid, hi = p[prefix + "gap_pct_min_median_max"]
        print(f"{label}    integral excess over counter (% min/median/max) {lo:.4f} / {mid:.4f} / {hi:.4f}")
    print("Pooled D6 energy savings (%) by summation rule")
    print("Group     counter    trapezoid      left     right")
    for label, d in [("Both",p["paired"]), *p["by_suite"].items()]:
        print(f"{label:7}" + "".join(f"{d[k+'_saved_pct']:11.4f}" for k in ("counter","sampled","left","right")))
    print("\nTable 8    Accepted launch order with final prelaunch GPU utilization, tokens and scored seconds")
    print("Round  slot  arm  GPU %   tokens    seconds    counter kJ    integrated kJ")
    for i, row in enumerate(data["preflight"]):
        b, a = row["b"], row["a"]
        x = blocks[b-1][a]
        traces = [w["samples"] for w in data["windows"][2*i:2*i+2]]
        integral = sum((v[0]-u[0])*(u[1]+v[1])/2e12 for points in traces for u,v in pairwise(points))
        print(f"{b:5} {i%5+1:5} {a:>4} {row['utilization_pct']:6} {x['tokens']:8}"
              f" {x['sec']:10.2f} {x['gpu']/1000:13.3f} {integral:16.3f}")
    adjacent = sum(row.index("B0") == row.index("D6")+1 for row in data["schedule"])
    print(f"D6 immediately preceded B0 in {adjacent} of 5 rounds.")



# Frozen numerical targets. Calculations above use the measurements alone.
SCORES = {'totals': {'B0': {'clipped': 2,
                   'count': 1820,
                   'est': 419163.934866125,
                   'est_eff': 4.155891895986638,
                   'gpu': 330528.073,
                   'gpu_eff': 5.270354146287599,
                   'host': 60.157824799613756,
                   'passed': 1742,
                   'peak': 21947.59375,
                   'rate': 168.3737582292505,
                   'sec': 1473.38874305,
                   'strict': 962,
                   'tokens': 248080},
            'C8': {'clipped': 3,
                   'count': 1820,
                   'est': 539389.8667901875,
                   'est_eff': 3.2314288927455768,
                   'gpu': 355589.581,
                   'gpu_eff': 4.901718422396634,
                   'host': 113.75579641016634,
                   'passed': 1743,
                   'peak': 21544.28125,
                   'rate': 154.77634155004523,
                   'sec': 1615.74435405,
                   'strict': 956,
                   'tokens': 250079},
            'D6': {'clipped': 3,
                   'count': 1820,
                   'est': 374046.9979503125,
                   'est_eff': 4.670536081222786,
                   'gpu': 292656.545,
                   'gpu_eff': 5.9694547408806455,
                   'host': 61.70114458792799,
                   'passed': 1747,
                   'peak': 22754.7109375,
                   'rate': 188.0847227400091,
                   'sec': 1319.107668,
                   'strict': 962,
                   'tokens': 248104},
            'M1': {'clipped': 4,
                   'count': 1820,
                   'est': 396431.545767375,
                   'est_eff': 4.4093362868396,
                   'gpu': 307081.359,
                   'gpu_eff': 5.692302540578505,
                   'host': 64.93736063921457,
                   'passed': 1748,
                   'peak': 22937.25390625,
                   'rate': 181.51607770035062,
                   'sec': 1375.9442313,
                   'strict': 971,
                   'tokens': 249756},
            'S8': {'clipped': 2,
                   'count': 1820,
                   'est': 655715.4816775625,
                   'est_eff': 2.6612151897582854,
                   'gpu': 428398.651,
                   'gpu_eff': 4.07330881160968,
                   'host': 111.21398893696583,
                   'passed': 1745,
                   'peak': 19322.46875,
                   'rate': 121.66193314634738,
                   'sec': 2043.9589736,
                   'strict': 962,
                   'tokens': 248672}},
 'compare': {'B0': {'est': 0.0,
                    'memory': 0.0,
                    'offset': 0.0,
                    'rate': 0.0,
                    'saved': 0.0,
                    'slope': 1.0,
                    'time': 0.0},
             'C8': {'est': -28.682317805433577,
                    'memory': 403.3125,
                    'offset': -15.510812671064725,
                    'rate': -8.075733904265302,
                    'saved': -7.582263065443162,
                    'slope': 0.91189471859012,
                    'time': -9.661782178769451},
             'D6': {'est': 10.763554104487117,
                    'memory': -807.1171875,
                    'offset': 28.709959708914365,
                    'rate': 11.706672534992645,
                    'saved': 11.457885454709926,
                    'slope': 1.1169586674330512,
                    'time': 10.471172375772941},
             'M1': {'est': 5.423269324449498,
                    'memory': -989.66015625,
                    'offset': 17.04045372380201,
                    'rate': 7.80544403671628,
                    'saved': 7.0937133379287864,
                    'slope': 1.0708201026853639,
                    'time': 6.613632159852411},
             'S8': {'est': -56.43413641657617,
                    'memory': 2625.125,
                    'offset': -47.88284856208331,
                    'rate': -27.74293665126979,
                    'saved': -29.61036777048589,
                    'slope': 0.7208504486051098,
                    'time': -38.725029849820004}},
 'paired': [{'est': 11.053717428786314,
             'memory': -531.125,
             'offset': 28.570590858177557,
             'rate': 12.542504023168878,
             'saved': 11.350832443957849,
             'slope': 1.1210140798276451,
             'time': 10.79505440701074},
            {'est': 10.039265133689302,
             'memory': -863.6328125,
             'offset': 27.104897486250984,
             'rate': 6.211762469775328,
             'saved': 10.84138956732702,
             'slope': 1.1126487814796304,
             'time': 10.124379171100784},
            {'est': 10.907300310222423,
             'memory': -685.875,
             'offset': 29.215415595320337,
             'rate': 14.899731239519266,
             'saved': 11.676901129997496,
             'slope': 1.1167298506535588,
             'time': 10.452828012544257},
            {'est': 10.726056979013887,
             'memory': -669.875,
             'offset': 29.035468521912083,
             'rate': 12.751554763937234,
             'saved': 11.616920605056425,
             'slope': 1.1155627629750287,
             'time': 10.359144891753214},
            {'est': 11.175452883539094,
             'memory': -660.0,
             'offset': 29.95645414784881,
             'rate': 12.303802939749197,
             'saved': 11.94120691892222,
             'slope': 1.1188323201780883,
             'time': 10.621101842961899}],
 'sensitivity': [{'est': 10.678127341302623,
                  'memory': -863.6328125,
                  'offset': 28.749974327166196,
                  'rate': 11.482633985477708,
                  'saved': 11.488801263310599,
                  'slope': 1.1157943055403792,
                  'time': 10.377746594100056},
                 {'est': 10.970729650111533,
                  'memory': -531.125,
                  'offset': 29.163875481641067,
                  'rate': 13.139656520841703,
                  'saved': 11.631735856720349,
                  'slope': 1.1181775143944264,
                  'time': 10.568761477771982},
                 {'est': 10.730963208255561,
                  'memory': -807.1171875,
                  'offset': 28.593670541202332,
                  'rate': 10.911695980037361,
                  'saved': 11.407588740382934,
                  'slope': 1.117011310825999,
                  'time': 10.475391761205376},
                 {'est': 10.771915710387791,
                  'memory': -807.1171875,
                  'offset': 28.636217758560612,
                  'rate': 11.447705973056777,
                  'saved': 11.421967790650445,
                  'slope': 1.117274900705798,
                  'time': 10.496512597903507},
                 {'est': 10.671306076186749,
                  'memory': -807.1171875,
                  'offset': 28.42750443004979,
                  'rate': 11.563015845614588,
                  'saved': 11.348205798066024,
                  'slope': 1.1165340982636558,
                  'time': 10.43712847147975}],
 'stream': {'B0': {'both_ok': 10,
                   'cold': 5,
                   'control': 1001.04065,
                   'extra': 111.77629999999999,
                   'extra_range': [70.42459999999994, 150.21829999999989],
                   'faster': 10,
                   'max_cached': 3103,
                   'min_cached': 3100,
                   'paired': 924.575,
                   'prime_exact': 9,
                   'prime_ms': 562.39005,
                   'prompt_control': 974.4275,
                   'prompt_reuse': 68.822,
                   'remaining': [17],
                   'reuse': 81.66705,
                   'slower': 5},
            'D6': {'both_ok': 10,
                   'cold': 5,
                   'control': 1024.00535,
                   'extra': 162.1173000000001,
                   'extra_range': [145.03329999999994, 261.00660000000016],
                   'faster': 10,
                   'max_cached': 3103,
                   'min_cached': 3100,
                   'paired': 920.0033500000001,
                   'prime_exact': 9,
                   'prime_ms': 598.85445,
                   'prompt_control': 1004.4845,
                   'prompt_reuse': 84.34549999999999,
                   'remaining': [17],
                   'reuse': 105.21995,
                   'slower': 5}},
 'distinct_discordant': 22,
 'rechecked': 82,
 'clipped': 14,
 'blocks': [{'B0': {'tokens': 49812,
                    'sec': 329.8584181,
                    'passed': 348,
                    'gpu': 74064.14499999999,
                    'rate': 151.01024338538778,
                    'peak': 21947.59375},
             'C8': {'tokens': 49525,
                    'sec': 353.1691169,
                    'passed': 349,
                    'gpu': 78249.312,
                    'rate': 140.23026824857686,
                    'peak': 21466.03125},
             'D6': {'tokens': 50008,
                    'sec': 294.25002240000003,
                    'passed': 352,
                    'gpu': 65657.248,
                    'rate': 169.95070923739715,
                    'peak': 22478.71875},
             'M1': {'tokens': 50177,
                    'sec': 306.00824465000005,
                    'passed': 352,
                    'gpu': 68460.82400000001,
                    'rate': 163.97270621708392,
                    'peak': 22776.03125},
             'S8': {'tokens': 49766,
                    'sec': 445.57668755,
                    'passed': 350,
                    'gpu': 95187.14799999999,
                    'rate': 111.68896710830626,
                    'peak': 19322.46875}},
            {'B0': {'tokens': 50820,
                    'sec': 323.5652774,
                    'passed': 348,
                    'gpu': 72705.394,
                    'rate': 157.06258844695182,
                    'peak': 21891.078125},
             'C8': {'tokens': 50423,
                    'sec': 353.92372695,
                    'passed': 347,
                    'gpu': 78485.885,
                    'rate': 142.46854946552773,
                    'peak': 21544.28125},
             'D6': {'tokens': 48512,
                    'sec': 290.80630184999995,
                    'passed': 351,
                    'gpu': 64823.11899999999,
                    'rate': 166.81894337015726,
                    'peak': 22754.7109375},
             'M1': {'tokens': 49249,
                    'sec': 294.72483650000004,
                    'passed': 349,
                    'gpu': 66038.121,
                    'rate': 167.10162802991323,
                    'peak': 22728.453125},
             'S8': {'tokens': 50258,
                    'sec': 431.84335145,
                    'passed': 351,
                    'gpu': 92488.02799999999,
                    'rate': 116.3801638516577,
                    'peak': 19219.828125}},
            {'B0': {'tokens': 49421,
                    'sec': 275.52137245,
                    'passed': 348,
                    'gpu': 61729.34,
                    'rate': 179.372654689315,
                    'peak': 21623.53515625},
             'C8': {'tokens': 50976,
                    'sec': 311.31799309999997,
                    'passed': 351,
                    'gpu': 68049.862,
                    'rate': 163.74254341163555,
                    'peak': 21537.48828125},
             'D6': {'tokens': 50849,
                    'sec': 246.72159725,
                    'passed': 346,
                    'gpu': 54521.266,
                    'rate': 206.0986981552139,
                    'peak': 22309.41015625},
             'M1': {'tokens': 50194,
                    'sec': 259.76894925,
                    'passed': 350,
                    'gpu': 57866.93,
                    'rate': 193.22555734593826,
                    'peak': 22937.25390625},
             'S8': {'tokens': 48925,
                    'sec': 382.9457766,
                    'passed': 348,
                    'gpu': 79117.66200000001,
                    'rate': 127.75960198434005,
                    'peak': 19299.8203125}},
            {'B0': {'tokens': 48812,
                    'sec': 271.7960362,
                    'passed': 347,
                    'gpu': 60895.742,
                    'rate': 179.5905513650754,
                    'peak': 21610.34765625},
             'C8': {'tokens': 48887,
                    'sec': 294.27341079999997,
                    'passed': 350,
                    'gpu': 64355.33,
                    'rate': 166.1278192518235,
                    'peak': 21159.41015625},
             'D6': {'tokens': 49335,
                    'sec': 243.640291,
                    'passed': 350,
                    'gpu': 53821.532,
                    'rate': 202.49113887324984,
                    'peak': 22280.22265625},
             'M1': {'tokens': 50256,
                    'sec': 257.94011795,
                    'passed': 348,
                    'gpu': 57427.973,
                    'rate': 194.835919280078,
                    'peak': 22569.41015625},
             'S8': {'tokens': 49654,
                    'sec': 391.6041387,
                    'passed': 347,
                    'gpu': 80752.08,
                    'rate': 126.79641273668693,
                    'peak': 19193.53515625}},
            {'B0': {'tokens': 49215,
                    'sec': 272.6476389,
                    'passed': 351,
                    'gpu': 61133.452,
                    'rate': 180.50770657159723,
                    'peak': 21693.66015625},
             'C8': {'tokens': 50268,
                    'sec': 303.06010630000003,
                    'passed': 346,
                    'gpu': 66449.192,
                    'rate': 165.86808674263307,
                    'peak': 21283.66015625},
             'D6': {'tokens': 49400,
                    'sec': 243.6894555,
                    'passed': 348,
                    'gpu': 53833.380000000005,
                    'rate': 202.71701907922724,
                    'peak': 22353.66015625},
             'M1': {'tokens': 49880,
                    'sec': 257.50208295,
                    'passed': 349,
                    'gpu': 57287.511,
                    'rate': 193.70717094232344,
                    'peak': 22745.41015625},
             'S8': {'tokens': 50069,
                    'sec': 391.9890193,
                    'passed': 349,
                    'gpu': 80853.73300000001,
                    'rate': 127.73061880511713,
                    'peak': 19197.66015625}}],
 'by_suite': {'code': {'B0': {'passed': 763},
                       'C8': {'passed': 765},
                       'D6': {'passed': 768},
                       'M1': {'passed': 765},
                       'S8': {'passed': 764}},
              'math': {'B0': {'passed': 979},
                       'C8': {'passed': 978},
                       'D6': {'passed': 979},
                       'M1': {'passed': 983},
                       'S8': {'passed': 981}}},
 'detail': {'B0': {'median': 2.78568215, 'p95': 6.387283, 'before': [28, 33, 16, 8, 9], 'changes': 19},
            'C8': {'median': 2.9790487, 'p95': 7.3265386, 'before': [32, 34, 14, 10, 11], 'changes': 21},
            'D6': {'median': 2.43994725,
                   'p95': 5.7184504,
                   'before': [31, 29, 9, 11, 15],
                   'changes': 15,
                   'pairs': [{'arm_wilson': [94.32685599882774, 98.10426938058046],
                              'base_wilson': [92.97977042242618, 97.27650494805478],
                              'exact': 0.21875,
                              'gains': 5,
                              'limits': [-0.21519054737102525, 2.412992745173223],
                              'losses': 1,
                              'pp': 1.098901098901099},
                             {'arm_wilson': [93.98625399137208, 97.9011588858043],
                              'base_wilson': [92.97977042242618, 97.27650494805478],
                              'exact': 0.453125,
                              'gains': 5,
                              'limits': [-0.5979151040322386, 2.246266752383887],
                              'losses': 2,
                              'pp': 0.8241758241758242},
                             {'arm_wilson': [92.31941815922615, 96.84943220679119],
                              'base_wilson': [92.97977042242618, 97.27650494805478],
                              'exact': 0.7744140625,
                              'gains': 5,
                              'limits': [-2.413847511099904, 1.3149464121988048],
                              'losses': 7,
                              'pp': -0.5494505494505495},
                             {'arm_wilson': [93.64837118386046, 97.69532919108413],
                              'base_wilson': [92.64864710777861, 97.06391576047052],
                              'exact': 0.5078125,
                              'gains': 6,
                              'limits': [-0.7889586879368996, 2.4373103362885478],
                              'losses': 3,
                              'pp': 0.8241758241758242},
                             {'arm_wilson': [92.97977042242618, 97.27650494805478],
                              'base_wilson': [93.98625399137208, 97.9011588858043],
                              'exact': 0.453125,
                              'gains': 2,
                              'limits': [-2.246266752383887, 0.5979151040322386],
                              'losses': 5,
                              'pp': -0.8241758241758242}]},
            'M1': {'median': 2.57873985, 'p95': 5.9847788, 'before': [31, 29, 12, 9, 11], 'changes': 14},
            'S8': {'median': 3.83372, 'p95': 9.1104039, 'before': [32, 35, 26, 16, 8], 'changes': 13}}}

DEVICE = {'reading_count': 71807,
 'gap_pct_min_median_max': [9.840794137949317, 10.058754536040826, 10.330420089964498],
 'interior_gap_pct_min_median_max': [9.94004344816435, 10.152685558120078, 10.370260313903469],
 'by_arm': {'B0': {'counter_avg_w': 224.33188427637077,
                   'counter_j': 330528.073,
                   'counter_mean_round_kj': 66.1056146,
                   'left_j': 363863.0218496009,
                   'right_j': 363892.5883305684,
                   'sampled_avg_w': 246.96659778792431,
                   'sampled_j': 363877.8050900847,
                   'sampled_mean_round_kj': 72.77556101801693,
                   'seconds': 1473.38874305},
            'C8': {'counter_avg_w': 220.0778731540572,
                   'counter_j': 355589.581,
                   'counter_mean_round_kj': 71.1179162,
                   'left_j': 391471.8782126473,
                   'right_j': 391489.8976028272,
                   'sampled_avg_w': 242.29135440050106,
                   'sampled_j': 391480.8879077372,
                   'sampled_mean_round_kj': 78.29617758154744,
                   'seconds': 1615.74435405},
            'D6': {'counter_avg_w': 221.8594828151662,
                   'counter_j': 292656.545,
                   'counter_mean_round_kj': 58.531309,
                   'left_j': 322166.2978403448,
                   'right_j': 322213.8276360633,
                   'sampled_avg_w': 244.2484950653808,
                   'sampled_j': 322190.062738204,
                   'sampled_mean_round_kj': 64.4380125476408,
                   'seconds': 1319.107668},
            'M1': {'counter_avg_w': 223.1786376326225,
                   'counter_j': 307081.359,
                   'counter_mean_round_kj': 61.416271800000004,
                   'left_j': 338034.6807829031,
                   'right_j': 338089.3803946561,
                   'sampled_avg_w': 245.69457315096025,
                   'sampled_j': 338062.0305887796,
                   'sampled_mean_round_kj': 67.61240611775591,
                   'seconds': 1375.9442313},
            'S8': {'counter_avg_w': 209.59258797913478,
                   'counter_j': 428398.651,
                   'counter_mean_round_kj': 85.67973020000001,
                   'left_j': 471391.49306943594,
                   'right_j': 471427.92114211374,
                   'sampled_avg_w': 230.6356013963855,
                   'sampled_j': 471409.70710577484,
                   'sampled_mean_round_kj': 94.28194142115497,
                   'seconds': 2043.9589736}},
 'rounds': [{'counter_saved_pct': 11.350832443957849,
             'left_saved_pct': 11.298839198516553,
             'right_saved_pct': 11.297881427428436,
             'sampled_saved_pct': 11.29836029850354},
            {'counter_saved_pct': 10.84138956732702,
             'left_saved_pct': 10.843198164179723,
             'right_saved_pct': 10.83420081881421,
             'sampled_saved_pct': 10.838699438320987},
            {'counter_saved_pct': 11.676901129997496,
             'left_saved_pct': 11.773896504387993,
             'right_saved_pct': 11.761630026261717,
             'sampled_saved_pct': 11.767762981546603},
            {'counter_saved_pct': 11.616920605056425,
             'left_saved_pct': 11.603778930122122,
             'right_saved_pct': 11.598501509440984,
             'sampled_saved_pct': 11.601140092543371},
            {'counter_saved_pct': 11.94120691892222,
             'left_saved_pct': 11.925997518710785,
             'right_saved_pct': 11.923702560739812,
             'sampled_saved_pct': 11.92484995451144}],
 'by_suite': {'code': {'counter_saved_pct': 11.487574420192937,
                       'left_saved_pct': 11.450509353761461,
                       'right_saved_pct': 11.451076131516501,
                       'sampled_saved_pct': 11.450792744250782},
              'math': {'counter_saved_pct': 11.422341299903183,
                       'left_saved_pct': 11.47018188029173,
                       'right_saved_pct': 11.456600485946733,
                       'sampled_saved_pct': 11.463390622826552}},
 'paired': {'counter_saved_pct': 11.457885454709926,
            'left_saved_pct': 11.459456307844063,
            'right_saved_pct': 11.453588787206403,
            'sampled_saved_pct': 11.456522428335546}}


def main():
    raw = Path(__file__).resolve().with_name("ENVIRONMENT_LOCK.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == LOCK_SHA256, "Evidence checksum mismatch")
    data = json.loads(raw)
    report(data, *verify(data))
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
