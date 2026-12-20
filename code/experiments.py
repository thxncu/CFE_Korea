"""Scenario list and resumable parallel runner.

usage: python experiments.py <hourly csv.gz> <results folder> [workers]
"""
import json, os, pathlib, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model  # noqa: E402

P = json.loads((HERE / "params.json").read_text(encoding="utf-8"))
_D = None
YEARS = (2023, 2024, 2025)
LOADS = ("flat", "k24", "k26", "k30", "k25")        # continuous load, primary metals, electronics, motor vehicles, metal products
FACT = ("Cement_1", "Cement_2", "Forge_1", "Forge_2", "Metal_1", "Metal_2", "Metal_3", "Paper", "Steel_1", "Steel_2")   # measured weekly patterns
OTHER = ("k10", "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19", "k20", "k21", "k22", "k23", "k27", "k28", "k29", "k31", "k32", "k33", "k63")
N = P["network_usage"]; ST = P["storage"]


def adder(y):
    return sum(v for v in N.values() if isinstance(v, float)) + P["uplift"][y] + P["trading_fee"][y]


def prices(y):
    """Price set of one calendar year (string key)."""
    d = dict(p_sol=P["solar_ppa_energy"][y], p_wind=P["wind_ppa_energy"][y], adder=adder(y),
             gp=P["green_premium"][y] + P["green_premium"]["collection_fee"], rec=P["rec_corporate"][y], recspot=P["rec_spot"][y],
             net_excess=P["network_basic_generation_krw_per_kw_month"] * 12 / 1000, loss=P["loss_rate"],
             ess=float(ST["capex_krw_per_usable_kwh"]), fom=ST["fom_fraction"], rate=ST["discount"], life=ST["life"], eta=ST["rte"], dur=float(ST["duration"]))
    return d


def data(path=None):
    global _D
    if _D is None:
        z = pd.read_csv(path or os.environ["CFE_HOURLY"], index_col=0, parse_dates=True)
        _D = z[~((z.index.month == 2) & (z.index.day == 29))]
    return _D


_FW = None; _FD = None


def daily(z, fac, seed, block=5):
    """Day-to-day variation on working days: a stationary block bootstrap (mean block length `block` working days) of one
    factory's measured working-day factors (use relative to the month's mean working day), drawn for this year and seed."""
    global _FD
    if _FD is None:
        _FD = pd.read_csv(pathlib.Path(os.environ["CFE_HOURLY"]).with_name("factory_daily_factors.csv"))
    x = _FD[_FD.factory == fac].factor.values; days = np.unique(z.index.normalize()[z.daytype.values == 0])
    g = np.random.default_rng(zlib.crc32(f"{fac}|{z.index[0].year}|{seed}".encode())); k = g.integers(len(x)); e = np.empty(len(days))
    for i in range(len(days)):
        e[i] = x[k]; k = g.integers(len(x)) if g.random() < 1 / block else (k + 1) % len(x)
    f = pd.Series(1 + e, index=days).reindex(z.index.normalize()).fillna(1.0).values
    return f


def weekly(z, l, we, dly=None, seed=0):
    """Weekly pattern: Saturday and Sunday-holiday use relative to working days, hour by hour, from one measured factory
    (`we` names it) or a single share for all non-working days; every month-hour mean is kept at its published value."""
    global _FW
    if isinstance(we, str):
        if _FW is None:
            _FW = pd.read_csv(pathlib.Path(os.environ["CFE_HOURLY"]).with_name("factory_daytype_ratios.csv")).set_index(["factory", "daytype", "hour"]).ratio
        w = np.ones(len(z)); h = z.index.hour.values; d = z.daytype.values
        for k, c in ((1, "sat"), (2, "hol")):
            w[d == k] = _FW.loc[(we, c)].reindex(range(24)).values[h[d == k]]
    else:
        w = np.where(z.workday.values == 1, 1.0, we)
    if dly is not None:
        w = w * daily(z, dly, seed)
    return l * w / pd.Series(w, index=z.index).groupby([z.index.month, z.index.hour]).transform("mean").values


def year(y, load="flat", f="nuc", actual=False, sol="jeonnam", we=1.0, dly=None, seed=0):
    z = data(); z = z[z.index.year == y]
    fv = {"nuc": z.f_nuc.values, "all": z.f_all.values, "none": np.zeros(len(z)), "nucavg": np.full(len(z), z.f_nuc.mean())}[f]
    plan = "III"
    return dict(load=weekly(z, z["load_" + load].values, we, dly, seed), sol=z["sol_" + sol].values, win=z["wind"].values, f=fv,
                tar=z[("tariff_" if actual else "tariff25_") + plan].values, smp=z["smp" if actual else "smp25"].values)


def run(job):
    tag, yrs, alpha, dopt, popt = job
    ys = [year(y, **dopt) for y in yrs]
    p = prices(str(yrs[0]) if dopt.get("actual") else "2025"); p.update(popt)
    r = model.solve(ys, alpha, **p)
    r.update(tag=tag, years="+".join(map(str, yrs)), alpha=alpha, dopt=json.dumps(dopt), popt=json.dumps(popt))
    if r["status"] == "Optimal" and len(yrs) == 1 and tag in ("main",):
        for y in YEARS:                                      # out-of-sample use of the same capacities
            t = year(y, **dopt)
            b = model.solve([t], 0.0, fix=(r["Xs"], r["Xw"], r["E"]), objective="score", **{**p, "ann": 0.0})
            r[f"oos_pf_{y}"] = b["score"][0] if b["status"] == "Optimal" else None
            r[f"oos_rule_{y}"] = model.rule_dispatch(t, r["Xs"], r["Xw"], r["E"], p["loss"], p["eta"], p["dur"])
    if r["status"] == "Optimal" and len(yrs) == 3 and tag == "main":
        for y in YEARS:
            r[f"oos_rule_{y}"] = model.rule_dispatch(year(y, **dopt), r["Xs"], r["Xw"], r["E"], p["loss"], p["eta"], p["dur"])
    return r


def jobs():
    J = []; A = (0.0, .5, .6, .7, .8, .85, .9, .95, .98, .99, 1.0); A6 = (0.0, .8, .9, .95, .98, 1.0); menus = (("S", dict(wind=False)), ("SW", dict(wind=True)))
    one = [(y,) for y in YEARS]; B = YEARS
    for m, mo in menus:
        for ld in LOADS:
            for a in (A if ld == "flat" else A6):
                for ys in one + [B]:
                    J.append(("main", ys, a, dict(load=ld), mo))
        for ys in one:
            for ld in OTHER:                                 # all remaining industries of the statistic
                for a in ((0.0, .9, .98) if mo["wind"] else (0.0, .98)):
                    J.append(("atlas", ys, a, dict(load=ld), mo))
            for ld, fs in [(q, FACT) for q in LOADS] + [("k23", ("Cement_1", "Cement_2")), ("k17", ("Paper",))]:   # measured weekly patterns
                for we in fs:
                    for a in (0.0, .98):
                        J.append(("week", ys, a, dict(load=ld, we=we), mo))
            for ld in LOADS[1:]:                              # measured weekly pattern plus day-to-day variation of the same factory
                for fc in FACT:
                    for sd in ((1, 2) if mo["wind"] else (1,)):
                        for a in (0.0, .98):
                            J.append(("daily", ys, a, dict(load=ld, we=fc, dly=fc, seed=sd), mo))
            for a in (0.0, .9, .98, 1.0):
                for ld in LOADS:
                    J.append(("actual", ys, a, dict(load=ld, actual=True), mo))
            for f in ("none", "all", "nucavg"):
                for a in (((.5, .7) if f == "none" else ()) + (.8, .9, .95, .98, 1.0)):
                    J.append(("recog", ys, a, dict(f=f), mo))
            for st in ("none", "smprec", "retain"):
                for a in (0.0, .8, .9, .98, 1.0):
                    J.append(("settle", ys, a, {}, {**mo, "settle": st, **({"capsplit": True} if st == "smprec" and mo["wind"] else {})}))   # REC case: each technology capped at its own price
            for ins in ("rec", "none"):
                for ld in LOADS:
                    J.append(("instr", ys, 0.0, dict(load=ld), {**mo, "instr": ins}))
            for a in (.8, .9, .98):                          # targets with RECs as the only unbundled claim
                J.append(("instr_t", ys, a, {}, {**mo, "instr": "rec"}))
            J.append(("instr_nc", ys, 0.0, dict(f="none"), {**mo, "instr": "rec"}))   # REC-priced claim: score without nuclear credit
            if mo["wind"]:
                for rx in (1.2, 1.5):                        # corporate REC price 20% and 50% higher (liquidity)
                    for a in (0.0, .98):
                        J.append(("instr_rp", ys, a, {}, {**mo, "instr": "rec", "rec": round(rx * prices("2025")["rec"], 3)}))
            if mo["wind"]:
                for a in (.8, .9, .98, 1.0):                  # main case with each technology capped at its own contract price
                    J.append(("capsplit", ys, a, {}, {**mo, "settle": "smp", "capsplit": True}))
            for a in (.9, .98):
                fx = ST["fx_2025"]
                S = {"ess_low": dict(ess=ST["low_ember_usd_per_kwh"] * fx), "ess_high": dict(ess=ST["high_atb_6h_usd2022_per_kwh"] * ST["us_cpi_2025_over_2022"] * fx),
                     "eta75": dict(eta=.75), "rate7": dict(rate=.07), "sol+20": dict(p_sol=1.2 * P["solar_ppa_energy"]["2025"]), "sol-20": dict(p_sol=.8 * P["solar_ppa_energy"]["2025"]),
                     "dur4": dict(dur=4.0), "dur8": dict(dur=8.0), "net_off": dict(net_excess=0.0), "net_full": dict(peak=0.0), "fom0": dict(fom=0.0)}
                if mo["wind"]:
                    S.update({"win+20": dict(p_wind=1.2 * P["wind_ppa_energy"]["2025"]), "win-20": dict(p_wind=.8 * P["wind_ppa_energy"]["2025"])})
                for k, v in S.items():
                    J.append((k, ys, a, {}, {**mo, **v}))
                for rg in ("jeonbuk", "chungnam", "gyeongbuk", "gyeongnam", "gyeonggi", "gangwon"):
                    J.append(("region", ys, a, dict(sol=rg), mo))
    for ys in one:
        for a in (.7, .8, .9, .98, 1.0):
            for cap in (2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0):
                J.append(("windcap", ys, a, {}, dict(wind=True, wcap=cap)))
        for ld in LOADS:
            for g in (15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0):
                J.append(("gpprice", ys, 0.0, dict(load=ld), dict(wind=True, gp=g)))
    return J


def key(j):
    return json.dumps([j[0], list(j[1]), j[2], j[3], j[4]], sort_keys=True)


def equalised():
    """Administrative versus physical hourly matching of an uncured PPA (no storage), by averaging period."""
    out = []
    for y in YEARS:
        z = data(); z = z[z.index.year == y]; L = P["loss_rate"]
        for ld in LOADS + OTHER:
            l = z["load_" + ld]
            for mix, (a, b) in {"solar": (1, 0), "wind": (0, 1), "half": (.5, .5)}.items():
                g = a * z.sol_jeonnam / z.sol_jeonnam.sum() + b * z.wind / z.wind.sum()
                for q in (.25, .5, .75, 1.0, 1.25, 1.5):
                    s = g * q * l.sum(); r = {"year": y, "load": ld, "mix": mix, "Q": q}
                    r["hourly"] = np.minimum(s, l).sum() / l.sum()
                    r["monthly"] = np.minimum(s.groupby(z.index.month).transform("mean"), l).sum() / l.sum()
                    r["annual"] = np.minimum(s.mean(), l).sum() / l.sum()
                    r["volumetric"] = min(1.0, s.sum() / l.sum()); out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    os.environ["CFE_HOURLY"] = sys.argv[1]; R = pathlib.Path(sys.argv[2]); R.mkdir(parents=True, exist_ok=True)
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; f = R / "results.jsonl"
    done = {json.loads(q)["key"] for q in f.read_text().splitlines()} if f.exists() else set()
    J = [j for j in jobs() if key(j) not in done]; J.sort(key=lambda j: len(j[1])); t0 = time.time()
    equalised().to_csv(R / "equalised.csv", index=False)
    print(len(J), "to run,", len(done), "done", flush=True)
    with ProcessPoolExecutor(W) as ex, f.open("a") as fh:
        fu = {ex.submit(run, j): j for j in J}
        for i, q in enumerate(as_completed(fu), 1):
            r = q.result(); r["key"] = key(fu[q]); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            if i % 25 == 0 or i == len(J):
                print(i, "/", len(J), round(time.time() - t0), "s", flush=True)
