"""Revision runs: hourly-rule evaluation of the annual claim, robustness batch, and (version 4) the REC case and wind limits under the hourly rule.

usage: python revision.py <hourly csv.gz> <results folder> [workers]
Writes <results>/revision.jsonl (LP runs, resumable) and <results>/rule0.csv (annual-claim portfolios under the
statutory hourly rule: contracted output first meets the buyer's use in each hour, only the remainder is excess).
"""
import json, os, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model, experiments as ex  # noqa: E402

YEARS = ex.YEARS; LOADS = ex.LOADS; FACT = ex.FACT


def credit(y, p, cap=None):
    cap = p["p_sol"] if cap is None else cap
    if p["settle"] == "smp":
        return np.minimum(y["smp"], cap)
    if p["settle"] == "smprec":
        return np.minimum(y["smp"] + p["recspot"], cap)
    return np.zeros(len(y["load"]))


def credit_w(y, p):
    """Credit on the wind part of the excess: capped at the wind price when capsplit is set, else as for solar."""
    return credit(y, p, p["p_wind"]) if p.get("capsplit") else credit(y, p)


def excess_credit(y, p, s, wgen):
    """Credit (thousand KRW) on excess s; with capsplit the wind part is as large as wind output allows (as in model.py)."""
    sw = np.minimum(s, wgen) if p.get("capsplit") else 0.0
    return (credit(y, p) * (s - sw) + credit_w(y, p) * sw) / (1 - p["loss"])


def rule_cost(ys, p, Xs, Xw):
    """Cost (KRW/kWh) and scores of a no-storage portfolio under the hourly rule, for arrays of capacities."""
    Xs = np.atleast_1d(Xs)[:, None]; Xw = np.atleast_1d(Xw)[:, None]; L = p["loss"]; Y = len(ys)
    Dm = np.mean([y["load"].sum() for y in ys]); tot = 0.0; sc = []
    pk = p["peak"] if p["peak"] is not None else max(y["load"].max() for y in ys)
    for y in ys:
        ld = y["load"][None, :]; D = ld.sum(); gen = (Xs * y["sol"][None, :] + Xw * y["win"][None, :]) * (1 - L)
        r = np.minimum(gen, ld); s = gen - r; g = ld - r; R = r.sum(1)
        need = p["ann"] * D - R - (s.sum(1) if p["settle"] == "retain" else 0.0); need = np.maximum(need, 0.0)
        ip = {"gp": min(p["gp"], p["rec"]), "rec": p["rec"], "none": np.inf}[p["instr"]]
        kc = np.where(need > 1e-9, ip * need, 0.0) if np.isfinite(ip) else np.where(need > 1e-6, np.inf, 0.0)
        c = (p["p_sol"] * Xs[:, 0] * y["sol"].sum() + p["p_wind"] * Xw[:, 0] * y["win"].sum() + p["adder"] / (1 - L) * R
             + (y["tar"][None, :] * g).sum(1) - excess_credit(y, p, s, Xw * y["win"][None, :] * (1 - L)).sum(1) + kc)
        tot = tot + c / Y; sc.append(1 - ((1 - y["f"])[None, :] * g).sum(1) / D)
    tot = tot + p["net_excess"] * 1000 * np.maximum(Xs[:, 0] + Xw[:, 0] - pk, 0.0)
    return tot / Dm, np.array(sc).T


def rule_opt(ys, p):
    """Grid search, then a finer grid around the best point; wind only when the menu has it."""
    hi = 40.0; w = p["wind"]
    def best(gs, gw):
        S, W = np.meshgrid(gs, gw, indexing="ij"); S = S.ravel(); W = W.ravel(); out = []
        for i in range(0, len(S), 400):
            out.append(rule_cost(ys, p, S[i:i + 400], W[i:i + 400])[0])
        c = np.concatenate(out); k = int(np.argmin(c)); return S[k], W[k], c[k]
    s0, w0, _ = best(np.arange(0, hi + 1e-9, 1.0), np.arange(0, hi + 1e-9, 1.0) if w else [0.0])
    s1, w1, _ = best(np.unique(np.clip(np.arange(s0 - 1, s0 + 1 + 1e-9, .05), 0, None)), np.unique(np.clip(np.arange(w0 - 1, w0 + 1 + 1e-9, .05), 0, None)) if w else [0.0])
    s1, w1, _ = best(np.unique(np.clip(np.arange(s1 - .05, s1 + .05 + 1e-9, .005), 0, None)), np.unique(np.clip(np.arange(w1 - .05, w1 + .05 + 1e-9, .005), 0, None)) if w else [0.0])
    c, sc = rule_cost(ys, p, s1, w1)
    return dict(Xs=float(s1), Xw=float(w1), cost=float(c[0]), score=[float(q) for q in sc[0]])


def rule_detail(ys, p, Xs, Xw):
    """Shares of mean annual demand (generation, direct use, excess, grid) and cost components (KRW/kWh) of a no-storage
    portfolio under the hourly rule."""
    L = p["loss"]; Y = len(ys); Dm = np.mean([y["load"].sum() for y in ys]); o = {k: 0.0 for k in ("gen", "used", "excess", "grid", "c_ppa", "c_add", "c_grid", "c_credit", "c_instr")}
    pk = p["peak"] if p["peak"] is not None else max(y["load"].max() for y in ys)
    ip = {"gp": min(p["gp"], p["rec"]), "rec": p["rec"]}[p["instr"]]
    for y in ys:
        gen = (Xs * y["sol"] + Xw * y["win"]) * (1 - L); r = np.minimum(gen, y["load"]); s = gen - r; g = y["load"] - r; D = y["load"].sum()
        need = max(p["ann"] * D - r.sum() - (s.sum() if p["settle"] == "retain" else 0.0), 0.0)
        for k, v in (("gen", gen.sum()), ("used", r.sum()), ("excess", s.sum()), ("grid", g.sum()), ("c_ppa", p["p_sol"] * Xs * y["sol"].sum() + p["p_wind"] * Xw * y["win"].sum()),
                     ("c_add", p["adder"] / (1 - L) * r.sum()), ("c_grid", (y["tar"] * g).sum()), ("c_credit", -excess_credit(y, p, s, Xw * y["win"] * (1 - L)).sum()), ("c_instr", ip * need)):
            o[k] += v / (Y * Dm)
    o["c_net"] = p["net_excess"] * 1000 * max(Xs + Xw - pk, 0.0) / Dm; o["c_ess"] = 0.0
    return o


def augment(R):
    """Add generation, direct use, excess and grid shares to rule0.csv (re-evaluated at the chosen capacities)."""
    q = pd.read_csv(R / "rule0.csv"); rows = []
    q = q.drop(columns=[c for c in ("gen", "used", "excess", "grid", "c_ppa", "c_add", "c_grid", "c_credit", "c_instr", "c_net", "c_ess") if c in q.columns])
    for v in q.itertuples():
        dopt = json.loads(v.dopt); popt = json.loads(v.popt); yrs = [int(x) for x in str(v.years).split("+")]
        ys = [(year if v.tag.startswith("r2_") else ex.year)(y, **dopt) for y in yrs]
        p = dict(model.BASE); p.update(ex.prices(str(yrs[0]) if dopt.get("actual") else "2025")); p.update(popt); rows.append(rule_detail(ys, p, v.Xs, v.Xw))
    q = pd.concat([q, pd.DataFrame(rows)], axis=1); q.to_csv(R / "rule0.csv", index=False)


def lp_cost_rule(r, ys, p):
    """Rule-consistent cost of an LP design: move simultaneous sale and purchase into direct use, true credit on the rest."""
    L = p["loss"]; tot = 0.0; Dm = np.mean([y["load"].sum() for y in ys]); sc = []; shift = 0.0
    for y, f in zip(ys, r["flows"]):
        d, g, s = f[0].copy(), f[1].copy(), f[4].copy(); m = np.minimum(s, g); d += m; g -= m; s -= m; shift += m.sum() / len(ys)
        D = y["load"].sum(); sc.append(float(1 - ((1 - y["f"]) * g).sum() / D))
        tot += (p["adder"] / (1 - L) * (d.sum() - f[0].sum()) - (y["tar"] * m).sum() + (credit(y, p) / (1 - L) * m).sum()
                - ((credit(y, p) - model_credit(y, p)) / (1 - L) * f[4]).sum())
    return r["cost"] + tot / (len(ys) * Dm), sc, shift / Dm


def model_credit(y, p, cap=None):
    v = credit(y, p, cap)
    return np.minimum(v, np.maximum((1 - p["loss"]) * y["tar"] - p["adder"], 0.0)) if p.get("capuse") else v


def rule_redispatch(r, ys, alpha, p):
    """Version 4 runs: keep the LP's contracts, force direct use to min(contracted output, load) in every hour (the
    statutory rule) and re-optimise storage and operation. The result is feasible under the rule, so its cost bounds the
    rule-consistent optimum from above; the LP, which may serve load from storage or the grid while selling or storing
    contracted output, bounds it from below."""
    L = p.get("loss", model.BASE["loss"])
    dm = [np.maximum(np.minimum((1 - L) * (r["Xs"] * y["sol"] + r["Xw"] * y["win"]), y["load"]) - 1e-9, 0.0) for y in ys]
    q = model.solve(ys, alpha, fixsw=(r["Xs"], r["Xw"]), dmin=dm, **p)
    if q["status"] != "Optimal":
        return dict(status_rule=q["status"])
    return dict(status_rule=q["status"], cost_rule=q["cost"], score_rule=q["score"], E_rule=q["E"], B_rule=q["B"], excess_rule=q["excess"],
                used_rule=q["used"], grid_rule=q["grid"], viol_rule=q["viol"], gap_rule=q["gap"], recon_rule=q["recon"])


def annual_jobs():
    """Every annual-claim (alpha = 0) run of experiments.py whose instrument lets the claim be bought."""
    return [j for j in ex.jobs() if j[2] == 0.0 and j[4].get("instr", "gp") != "none"]


def lp_jobs():
    J = []; menus = (("S", dict(wind=False)), ("SW", dict(wind=True))); A = (.8, .9, .95, .98, 1.0); A4 = (.8, .9, .98, 1.0)
    for m, mo in menus:
        for ld in LOADS:
            for y in YEARS:
                for a in A:
                    J.append(("r2_cap", (y,), a, dict(load=ld), {**mo, "capuse": True}))
            for a in A4:
                J.append(("r2_gen", (2024,), a, dict(load=ld), {**mo, "site": "gen"}))
        for fc in FACT:
            for sd in range(1, 21):
                J.append(("r2_boot", (2024,), .98, dict(load="k24", we=fc, dly=fc, seed=sd), mo))
            for sd in range(1, 6):
                J.append(("r2_noaug", (2024,), .98, dict(load="k24", we=fc, dly=fc + "|noaug", seed=sd), mo))
        for a in A4:
            for k, v in (("smp+20", dict(smpx=1.2)), ("smp-20", dict(smpx=.8)), ("tar+10", dict(tarx=1.1)), ("tar-10", dict(tarx=.9)),
                         ("season+10", dict(season=.1)), ("season-10", dict(season=-.1))):
                J.append(("r2_" + k, (2024,), a, v, mo))
        for ld in LOADS[1:]:
            for y in YEARS:
                for a in (.8, .98):
                    J.append(("r2_nonuc", (y,), a, dict(load=ld, f="none"), mo))
    for a in A4:
        for rg in ("gangwon", "gyeongbuk"):
            J.append(("r2_windreg", (2023,), a, dict(wreg=rg), dict(wind=True)))
    for y in YEARS:                                          # version 4: designs re-dispatched under the hourly rule
        for m, mo in menus:
            for a in (.8, .9, .95, .98, 1.0):
                J.append(("r4_main", (y,), a, {}, mo))
            for a in A4:
                J.append(("r4_rec", (y,), a, {}, {**mo, "settle": "smprec", "capsplit": True}))
        for wc in (10.0, 20.0, 40.0):                         # wind limits for the main and REC cases
            for a in (.8, .98):
                for st in ({}, dict(settle="smprec", capsplit=True)):
                    J.append(("r4_wc", (y,), a, {}, dict(wind=True, wcap=wc, **st)))
    return J


_W = None


def year(y, load="flat", f="nuc", we=1.0, dly=None, seed=0, smpx=1.0, tarx=1.0, season=0.0, wreg=None):
    drop = dly is not None and dly.endswith("|noaug")
    if drop:
        fd = ex._FD if ex._FD is not None else pd.read_csv(pathlib.Path(os.environ["CFE_HOURLY"]).with_name("factory_daily_factors.csv"))
        ex._FD = fd; keep = fd.copy(); dly = dly.split("|")[0]
        ex._FD = keep[~((keep.factory == dly) & (pd.to_datetime(keep.date).dt.month == 8))]
    t = ex.year(y, load=load, f=f, we=we, dly=dly, seed=seed)
    if drop:
        ex._FD = fd
    t["smp"] = t["smp"] * smpx; t["tar"] = t["tar"] * tarx
    if season:
        z = ex.data(); m = z.index[z.index.year == y].month
        w = 1 + season * np.where(np.isin(m, [12, 1, 2, 7, 8]), 1.0, -5 / 7)   # winter and high summer up, other months down; mean ~1
        t["load"] = t["load"] * w / w.mean()
    if wreg is not None:
        global _W
        if _W is None:
            _W = pd.read_csv(pathlib.Path(os.environ["CFE_HOURLY"]).with_name("wind_regional_2017_2025.csv"), index_col=0, parse_dates=True)
        v = _W[wreg][str(y)]; m = _W["mainland"][str(y)]; v = v.fillna(m * v.mean() / m[v.notna()].mean())   # December 2023: mainland shape
        v = v[~((v.index.month == 2) & (v.index.day == 29))].values; t["win"] = v * t["win"].mean() / v.mean()
    return t


def run(job):
    tag, yrs, alpha, dopt, popt = job
    ys = [year(y, **dopt) for y in yrs]; p = ex.prices("2025"); p.update(popt)
    r = model.solve(ys, alpha, flows=(tag == "r2_cap"), **p)
    if r["status"] == "Optimal" and tag == "r2_cap":
        q = dict(model.BASE); q.update(p); r["cost_rule"], r["score_rule"], r["shift"] = lp_cost_rule(r, ys, q)
    if r["status"] == "Optimal" and tag.startswith("r4_"):
        r.update(rule_redispatch(r, ys, alpha, p))
    r.pop("flows", None)
    r.update(tag=tag, years="+".join(map(str, yrs)), alpha=alpha, dopt=json.dumps(dopt), popt=json.dumps(popt))
    return r


def key(j):
    return json.dumps([j[0], list(j[1]), j[2], j[3], j[4]], sort_keys=True)


def annual_items():
    I = [("old", j) for j in annual_jobs()]
    for mo in (dict(wind=False), dict(wind=True)):
        for fc in FACT:
            I += [("r2_boot", (dict(load="k24", we=fc, dly=fc, seed=sd), mo)) for sd in range(1, 21)]
            I += [("r2_noaug", (dict(load="k24", we=fc, dly=fc + "|noaug", seed=sd), mo)) for sd in range(1, 6)]
        for k, v in (("smp+20", dict(smpx=1.2)), ("smp-20", dict(smpx=.8)), ("tar+10", dict(tarx=1.1)), ("tar-10", dict(tarx=.9)),
                     ("season+10", dict(season=.1)), ("season-10", dict(season=-.1))):
            I.append(("r2_" + k, (v, mo)))
    return I


def annual_one(item):
    kind, j = item
    if kind == "old":
        tag, yrs, a, dopt, popt = j; ys = [ex.year(y, **dopt) for y in yrs]
        p = dict(model.BASE); p.update(ex.prices(str(yrs[0]) if dopt.get("actual") else "2025")); p.update(popt)
        r = rule_opt(ys, p); r.update(tag=tag, years="+".join(map(str, yrs)), dopt=json.dumps(dopt), popt=json.dumps(popt), key=ex.key(j))
    else:
        dopt, popt = j; p = dict(model.BASE); p.update(ex.prices("2025")); p.update(popt)
        r = rule_opt([year(2024, **dopt)], p); r.update(tag=kind, years="2024", dopt=json.dumps(dopt), popt=json.dumps(popt), key="")
    return r


def rule0_add(R, W=4):
    """Add the annual-claim runs of experiments.py that rule0.csv lacks (with the shares that augment() adds)."""
    q = pd.read_csv(R / "rule0.csv"); have = set(q.key.dropna())
    todo = [it for it in annual_items() if it[0] == "old" and ex.key(it[1]) not in have]
    if not todo:
        return 0
    with ProcessPoolExecutor(W) as exe:
        out = list(exe.map(annual_one, todo))
    rows = []
    for v in out:
        dopt = json.loads(v["dopt"]); popt = json.loads(v["popt"]); yrs = [int(x) for x in str(v["years"]).split("+")]
        ys = [ex.year(y, **dopt) for y in yrs]; p = dict(model.BASE); p.update(ex.prices(str(yrs[0]) if dopt.get("actual") else "2025")); p.update(popt)
        if max(v["Xs"], v["Xw"]) > 39.9:
            raise RuntimeError("rule search at its 40 MW bound: " + v["key"])
        rows.append({**v, "score": json.dumps(v["score"]), **rule_detail(ys, p, v["Xs"], v["Xw"])})
    pd.concat([q, pd.DataFrame(rows)[q.columns]], ignore_index=True).to_csv(R / "rule0.csv", index=False)
    return len(rows)


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "augment":
    os.environ["CFE_HOURLY"] = sys.argv[1]; augment(pathlib.Path(sys.argv[2])); sys.exit()
if __name__ == "__main__":
    os.environ["CFE_HOURLY"] = sys.argv[1]; R = pathlib.Path(sys.argv[2]); R.mkdir(parents=True, exist_ok=True)
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; f = R / "revision.jsonl"; t0 = time.time()
    if not (R / "rule0.csv").exists():
        with ProcessPoolExecutor(W) as exe:
            out = list(exe.map(annual_one, annual_items(), chunksize=8))
        pd.DataFrame(out).to_csv(R / "rule0.csv", index=False); print("rule0 done", len(out), round(time.time() - t0), "s", flush=True)
    elif (R / "rule0.csv").exists() and "gen" in pd.read_csv(R / "rule0.csv", nrows=1).columns:
        print("rule0 rows added:", rule0_add(R, W), flush=True)
    done = {json.loads(q)["key"] for q in f.read_text().splitlines()} if f.exists() else set()
    J = [j for j in lp_jobs() if key(j) not in done]
    print(len(J), "LPs to run,", len(done), "done", flush=True)
    with ProcessPoolExecutor(W) as exe, f.open("a") as fh:
        fu = {exe.submit(run, j): j for j in J}
        for i, q in enumerate(as_completed(fu), 1):
            r = q.result(); r["key"] = key(fu[q]); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            if i % 25 == 0 or i == len(J):
                print(i, "/", len(J), round(time.time() - t0), "s", flush=True)
