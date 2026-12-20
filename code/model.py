"""Firm-level clean-electricity procurement LP.

Units: MWh, MW, thousand KRW.  First stage: contracted solar MW, wind MW, usable
storage MWh, storage MW, contracted generation MW above billed demand.  Second
stage: hourly flows for one or several weather years (equal weights).

Settlement of hourly excess generation
  smp     excess sold at min(hourly SMP, contract price), credited to the buyer;
          attributes of excess stay with the generator (statutory hourly rule)
  none    no credit to the buyer
  smprec  SMP plus REC spot value credited, capped at the contract price
  retain  no credit, but excess attributes count in the buyer's annual ledger
capsplit=True splits the excess by technology and caps each part at its own contract price (sensitivity; by default all excess
is capped at the solar contract price)
solve(..., fixsw=(Xs, Xw), dmin=[...]) fixes the contracts and sets a floor on direct use in each hour, so that contracted
output first meets the buyer's use (the statutory hourly rule); revision.py uses it to re-dispatch LP designs under the rule.
Instruments for the annual claim: gp (Green Premium and REC), rec, none
Storage site: load (behind the buyer's meter, charged with delivered PPA energy; default) or gen (at the generator,
charged before network losses; discharge is delivered through the network and bears losses and per-kWh charges)
"""
from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp
import highspy

BASE = dict(p_sol=154.664, p_wind=163.846, loss=0.0352, adder=16.60, net_excess=8.00832,
            ess=336800.0, ess_p=0.0, fom=0.0231, rate=0.045, life=15, eta=0.85, dur=6.0, fixdur=True,
            gp=10.322, rec=76.301, recspot=72.012, instr="gp", settle="smp", ann=1.0,
            wind=True, wcap=None, peak=None, site="load", peakcap=False, capuse=False, capsplit=False)


def crf(r, n):
    return 1.0 / n if r == 0 else r / (1 - (1 + r) ** -n)


def solve(years, alpha, fix=None, objective="cost", flows=False, time_limit=900.0, fixsw=None, dmin=None, **kw):
    p = dict(BASE); p.update(kw)
    Y = len(years); nt = [len(y["load"]) for y in years]
    XS, XW, E, B, P = range(5)
    H = 5; nK = 2 * Y; nh = 8 if kw.get("capsplit") else 7          # flows per hour (8th: wind part of the excess)
    nv = H + nK + nh * sum(nt)
    off = []; a = H + nK
    for n in nt:
        off.append(a); a += nh * n
    inf = highspy.kHighsInf
    c = np.zeros(nv); lb = np.zeros(nv); ub = np.full(nv, inf)
    R, C, V, lo, up = [], [], [], [], []
    row = 0

    def add(r, cc, v):
        r, cc, v = np.broadcast_arrays(r, cc, v)
        R.append(r.ravel()); C.append(cc.ravel()); V.append(v.ravel().astype(float))

    L = p["loss"]; rt = np.sqrt(p["eta"]); cost = objective == "cost"; gen = p["site"] == "gen"; kc = (1 - L) if gen else 1.0
    ann = crf(p["rate"], p["life"]) + p["fom"]
    if cost:
        c[E] = p["ess"] * ann; c[P] = p["ess_p"] * ann; c[B] = p["net_excess"] * 1000.0
    if not p["wind"]:
        ub[XW] = 0.0
    elif p["wcap"] is not None:
        ub[XW] = p["wcap"]

    def credit(y, cap=None):
        cap = p["p_sol"] if cap is None else cap
        if p["settle"] == "smp":
            v = np.minimum(y["smp"], cap)
        elif p["settle"] == "smprec":
            v = np.minimum(y["smp"] + p["recspot"], cap)
        else:
            v = np.zeros(len(y["load"]))
        if p["capuse"]:                                  # never worth more than using the same kWh on site: no gain from
            v = np.minimum(v, np.maximum((1 - L) * y["tar"] - p["adder"], 0.0))   # selling contracted output while buying
        return v

    for k, y in enumerate(years):
        n = nt[k]; I = np.arange(n); e1 = np.ones(n); w = 1.0 / Y
        o = lambda j: off[k] + j * n   # 0 direct 1 grid 2 charge 3 discharge 4 excess 5 curtailed 6 soc
        ld = y["load"]; D = ld.sum()
        add(row + I, XS, y["sol"] * (1 - L)); add(row + I, XW, y["win"] * (1 - L))
        for j in (0, 4, 5):
            add(row + I, o(j) + I, -e1)
        add(row + I, o(2) + I, -kc * e1)                      # charging (plant-side units when the store sits at the generator)
        lo.append(np.zeros(n)); up.append(np.zeros(n)); row += n
        for j, k_ in ((0, 1.0), (1, 1.0), (3, kc)):
            add(row + I, o(j) + I, k_ * e1)
        lo.append(ld); up.append(ld); row += n
        prev = I - 1; prev[0] = n - 1
        add(row + I, o(6) + I, e1); add(row + I, o(6) + prev, -e1)
        add(row + I, o(2) + I, -rt * e1); add(row + I, o(3) + I, e1 / rt)
        lo.append(np.zeros(n)); up.append(np.zeros(n)); row += n
        kg, kr = H + 2 * k, H + 2 * k + 1
        add(row, o(0) + I, 1.0); add(row, o(3) + I, kc); add(row, kg, 1.0); add(row, kr, 1.0)
        if p["settle"] == "retain":
            add(row, o(4) + I, 1.0)
        lo.append([p["ann"] * D]); up.append([inf]); row += 1
        ub[kg] = D if p["instr"] == "gp" else 0.0
        ub[kr] = D if p["instr"] in ("gp", "rec") else 0.0
        add(row, o(1) + I, 1 - y["f"])
        lo.append([-inf]); up.append([(1 - alpha) * D if alpha > 0 else inf]); row += 1
        for j, cap in ((2, P), (3, P), (6, E)):
            add(row + I, o(j) + I, e1); add(row + I, cap, -e1)
            lo.append(np.full(n, -inf)); up.append(np.zeros(n)); row += n
        if p["capsplit"]:                               # wind part <= excess, <= wind output; solar part <= solar output
            add(row + I, o(7) + I, e1); add(row + I, o(4) + I, -e1); lo.append(np.full(n, -inf)); up.append(np.zeros(n)); row += n
            add(row + I, o(7) + I, e1); add(row + I, XW, -(1 - L) * y["win"]); lo.append(np.full(n, -inf)); up.append(np.zeros(n)); row += n
            add(row + I, o(4) + I, e1); add(row + I, o(7) + I, -e1); add(row + I, XS, -(1 - L) * y["sol"]); lo.append(np.full(n, -inf)); up.append(np.zeros(n)); row += n
        for j in (0, 1, 3):
            ub[o(j):o(j + 1)] = ld / (kc if j == 3 else 1.0)
        if cost:
            c[XS] += w * p["p_sol"] * y["sol"].sum(); c[XW] += w * p["p_wind"] * y["win"].sum()
            c[o(1):o(2)] = w * y["tar"]
            c[o(0):o(1)] = w * p["adder"] / (1 - L)
            if gen:
                c[o(3):o(4)] = w * p["adder"]                 # per-kWh charges on discharge sent from the generator
            else:
                c[o(2):o(3)] = w * p["adder"] / (1 - L)
            c[o(4):o(5)] = -w * credit(y) / (1 - L)
            if p["capsplit"]:
                c[o(7):o(8)] = -w * (credit(y, p["p_wind"]) - credit(y)) / (1 - L)
            c[kg] = w * p["gp"]; c[kr] = w * p["rec"]
        else:
            c[o(1):o(2)] = w * (1 - y["f"])
    if p["peakcap"]:                                    # intake above billed demand pays the same network charge as B
        pk0 = p["peak"] if p["peak"] is not None else max(y["load"].max() for y in years)
        for k, y in enumerate(years):
            n = nt[k]; I = np.arange(n); o = lambda j: off[k] + j * n
            for j in ((0, 1) if gen else (0, 1, 2)):
                add(row + I, o(j) + I, 1.0)
            if gen:
                add(row + I, o(3) + I, kc)
            add(row + I, B, -1.0); lo.append(np.full(n, -inf)); up.append(np.full(n, pk0)); row += n
    if p["fixdur"]:
        add(row, E, 1.0); add(row, P, -p["dur"]); lo.append([0.0]); up.append([0.0]); row += 1
    pk = p["peak"] if p["peak"] is not None else max(y["load"].max() for y in years)
    add(row, XS, 1.0); add(row, XW, 1.0); add(row, B, -1.0); lo.append([-inf]); up.append([pk]); row += 1
    if fix is not None:
        for j in (XS, XW, E):
            lb[j] = ub[j] = fix[j]
    if fixsw is not None:                               # contracted capacities fixed, storage and operation re-optimised
        lb[XS] = ub[XS] = fixsw[0]; lb[XW] = ub[XW] = fixsw[1]
    if dmin is not None:                                # hourly rule: direct use at least min(contracted output, load)
        for k, n in enumerate(nt):
            lb[off[k]:off[k] + n] = dmin[k]
    A = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(row, nv))
    lo = np.concatenate([np.asarray(q, float) for q in lo]); up = np.concatenate([np.asarray(q, float) for q in up])
    h = highspy.Highs()
    for k_, v_ in (("output_flag", False), ("solver", "ipm"), ("threads", 1), ("time_limit", time_limit)):
        h.setOptionValue(k_, v_)
    M = highspy.HighsLp()
    M.num_col_ = nv; M.num_row_ = row; M.col_cost_ = c; M.col_lower_ = lb; M.col_upper_ = ub
    M.row_lower_ = lo; M.row_upper_ = up
    M.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    M.a_matrix_.start_ = A.indptr; M.a_matrix_.index_ = A.indices; M.a_matrix_.value_ = A.data
    t = time.time(); h.passModel(M); h.run()
    st = h.modelStatusToString(h.getModelStatus())
    if st != "Optimal":
        return dict(status=st, t=time.time() - t)
    s = h.getSolution(); x = np.array(s.col_value); lam = np.array(s.row_dual); rc = np.array(s.col_dual)
    Dm = float(np.mean([y["load"].sum() for y in years])); Ax = A @ x
    # independent optimality evidence: residuals and dual objective rebuilt from raw arrays
    viol = max(np.maximum(lo - Ax, 0)[lo > -1e29].max(), np.maximum(Ax - up, 0)[up < 1e29].max())
    bl = np.where(lam > 0, lo, up); dobj = float(np.sum(np.where(np.abs(lam) > 0, lam * np.where(np.abs(bl) < 1e29, bl, 0), 0)))
    bc = np.where(rc > 0, lb, ub); dobj += float(np.sum(np.where(np.abs(rc) > 0, rc * np.where(np.abs(bc) < 1e29, bc, 0), 0)))
    obj = float(c @ x)
    out = dict(status=st, t=time.time() - t, cost=obj / Dm, Xs=x[XS], Xw=x[XW], E=x[E], P=x[P], B=x[B],
               viol=float(viol), stat=float(np.abs(c - A.T @ lam - rc).max()), gap=abs(obj - dobj) / max(1.0, abs(obj)))
    agg = {q: 0.0 for q in ("gen", "used", "excess", "curt", "grid", "dis", "chg", "Kg", "Kr", "c_ppa", "c_add", "c_grid", "c_credit", "c_instr")}
    score, keep, pchg = [], [], 0.0
    for k, y in enumerate(years):
        n = nt[k]; f = [x[off[k] + j * n: off[k] + (j + 1) * n] for j in range(nh)]
        D = y["load"].sum(); w = 1 / (Y * Dm); pchg = max(pchg, float(f[2].max()))
        score.append(float(1 - ((1 - y["f"]) * f[1]).sum() / D)); intake = f[0] + f[1] + (kc * f[3] if gen else f[2])
        agg["gen"] += w * (x[XS] * y["sol"].sum() + x[XW] * y["win"].sum()) * (1 - L)
        for q, v in (("used", f[0].sum() + (kc * f[3].sum() if gen else f[2].sum())), ("excess", f[4].sum()), ("curt", f[5].sum()), ("grid", f[1].sum()),
                     ("dis", f[3].sum()), ("chg", f[2].sum()), ("Kg", x[H + 2 * k]), ("Kr", x[H + 2 * k + 1]),
                     ("c_ppa", p["p_sol"] * x[XS] * y["sol"].sum() + p["p_wind"] * x[XW] * y["win"].sum()),
                     ("c_add", p["adder"] / (1 - L) * f[0].sum() + (p["adder"] * f[3].sum() if gen else p["adder"] / (1 - L) * f[2].sum())), ("c_grid", (y["tar"] * f[1]).sum()),
                     ("c_credit", -(credit(y) / (1 - L) * f[4]).sum() - ((credit(y, p["p_wind"]) - credit(y)) / (1 - L) * f[7]).sum() if p["capsplit"] else -(credit(y) / (1 - L) * f[4]).sum()),
                     ("c_instr", p["gp"] * x[H + 2 * k] + p["rec"] * x[H + 2 * k + 1])):
            agg[q] += w * float(v)
        keep.append(f); agg.setdefault("peak_intake", 0.0); agg["peak_intake"] = max(agg["peak_intake"], float(intake.max()))
    out.update(agg)
    out["c_net"] = p["net_excess"] * 1000 * x[B] / Dm
    out["c_ess"] = (p["ess"] * x[E] + p["ess_p"] * x[P]) * ann / Dm
    if cost:
        out["recon"] = out["cost"] - sum(out[q] for q in ("c_ppa", "c_add", "c_grid", "c_credit", "c_instr", "c_net", "c_ess"))
    out["score"] = score; out["peak_chg"] = pchg
    if flows:
        out["flows"] = keep
    return out


def rule_dispatch(y, xs, xw, e, loss=0.0352, eta=0.85, dur=6.0):
    """No-foresight rule: store any excess when room exists, discharge on any deficit."""
    rt = np.sqrt(eta); pw = e / dur; soc = 0.0; g = (xs * y["sol"] + xw * y["win"]) * (1 - loss); ld = y["load"]
    grid = np.zeros(len(ld))
    for _ in range(2):                       # second pass starts from the first pass's closing inventory
        for t in range(len(ld)):
            net = g[t] - ld[t]
            if net >= 0:
                ch = min(net, pw, (e - soc) / rt); soc += rt * ch; grid[t] = 0.0
            else:
                ds = min(-net, pw, soc * rt); soc -= ds / rt; grid[t] = -net - ds
    return float(1 - ((1 - y["f"]) * grid).sum() / ld.sum())
