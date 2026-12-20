"""Numbers quoted in the manuscript and Markdown versions of its tables, computed from results.jsonl.

usage: python quoted_numbers.py <results folder> <inputs folder> <source zip folder> <output folder>
Writes numbers.json (placeholder -> text) and mdtables.json (table name -> Markdown).
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import summarise, experiments
from summarise import Y, J

GP_TWH_2025 = 11.1   # Green Premium volume sold in the three 2025 rounds (KEPCO, 2025a; Section 2.1 of the paper)
LD = {"flat": "Flat", "k24": "Primary metals", "k26": "Electronics", "k30": "Motor vehicles", "k25": "Metal products"}; SH = {"flat": "f", "k24": "p", "k26": "e", "k30": "v", "k25": "m"}; INDS = ("k24", "k26", "k30", "k25"); MN = {"S": "Solar", "SW": "Solar and wind"}


def rng(v, n=0):
    v = [float(q) for q in np.ravel(v)]; a, b = (f"{x:.{n}f}" for x in (min(v), max(v))); a, b = (("0" if float(x) == 0 else x) if n == 0 else x for x in (a, b))
    return a if a == b else (f"{a}--{b}" if not a.startswith("-") else f"{a} to {b}".replace("-", "−"))


def md(rows, head):
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head)] + rows])


def fleet(Z, h):
    """Fleet statistics that need the source archive: growth of market solar capacity, 2023-2025, and 2025 mainland wind capacity (MW)."""
    import build_inputs
    a = build_inputs.Archive(Z); q = a.csv("A2_연료원별거래량/A2_연료원별_시간별거래량_2025_KPX.csv"); q.columns = ["d", "h", "fuel", "cap", "mwh"]
    w = build_inputs.num(q[q.fuel.astype(str).str.strip() == "풍력"].cap).mean(); wm = float((build_inputs.num(q[q.fuel.astype(str).str.strip() == "풍력"].mwh).sum()))
    s = []
    for y in ("2023", "2024", "2025"):
        z = a.csv(f"A2_연료원별거래량/A2_연료원별_시간별거래량_{y}_KPX.csv") if y != "2024" else None
        if z is not None: z.columns = ["d", "h", "fuel", "cap", "mwh"]; s.append(build_inputs.num(z[z.fuel.astype(str).str.strip() == "태양광"].cap))
    capgrow = f"{100*(s[-1].iloc[-1]/s[0].iloc[0]-1):.0f}"
    # mainland wind capacity in 2025 recovered from the profile definition: output / capacity factor
    reg = a.csv("A3_지역별태양광풍력/A3_지역별태양광풍력_시간별_2025_KPX.csv"); reg.columns = ["d", "h", "reg", "src", "mwh"]
    mw = build_inputs.num(reg[(reg.src.str.strip() == "풍력") & ~reg.reg.str.contains("제주")].mwh).sum(); wcap = mw / h.wind["2025"].sum()
    return capgrow, wcap


def main(R, I, Z, O):
    d = summarise.load(R); P = experiments.P; n = {}; t = {}
    m = d[d.tag == "main"].set_index(["menu", "load", "alpha", "years"]).sort_index()
    cost = lambda mn, ld, a: m.cost.loc[(mn, ld, a)].reindex(list(Y))
    def tagged(tag, mn, a, **kw):
        q = d[(d.tag == tag) & (d.menu == mn) & (d.alpha == a)]
        for k, v in kw.items(): q = q[q[k] == v]
        q = q.set_index("years").cost.reindex(list(Y)); assert q.notna().all(), (tag, mn, a, kw); return q
    h = pd.read_csv(pathlib.Path(I) / "hourly_2023_2025.csv.gz", index_col=0, parse_dates=True); nt_ = (h.index.hour < 8) | (h.index.hour >= 22); night = lambda ld: h.loc[nt_, "load_" + ld].sum() / h["load_" + ld].sum(); rep = json.loads((pathlib.Path(I) / "input_report.json").read_text())
    pr = experiments.prices("2025"); g = P["green_premium"]; st = P["storage"]
    # inputs
    n |= {"gp23": f"{g['2023']:.2f}", "gp24": f"{g['2024']:.2f}", "gp25": f"{g['2025']:.2f}", "rec25": f"{P['rec_corporate']['2025']:.1f}", "gpfee": f"{pr['gp']:.2f}", "uplift25": f"{P['uplift']['2025']:.2f}",
          "dark25": f"{100*rep['dark_share']['2025']:.1f}", "dark23": f"{100*rep['dark_share']['2023']:.1f}", "tar25": f"{h.tariff_III['2025'].mean():.1f}",
          "ess_low_k": f"{st['low_ember_usd_per_kwh']*st['fx_2025']:,.0f}", "ess_high_k": f"{st['high_atb_6h_usd2022_per_kwh']*st['us_cpi_2025_over_2022']*st['fx_2025']:,.0f}"}
    import model
    crf = model.crf(st["discount"], st["life"]); n |= {"crf": f"{crf:.4f}", "essyr": f"{st['capex_krw_per_usable_kwh']*(crf+st['fom_fraction']):,.0f}", "gpshare": f"{100*pr['gp']/h.tariff_III['2025'].mean():.0f}"}
    sci = lambda v: "{:.0f} × 10^{:d}^".format(*(lambda e: (np.ceil(v / 10.0 ** e), e))(int(np.floor(np.log10(v))))).replace("^-", "^−")
    n |= {"njobs": len(d), "maxgap": sci(d.gap.max()), "maxviol": sci(d.viol.max()), "maxstat": sci(d["stat"].max()), "maxrecon": sci(d.recon.abs().max())}
    # wind fleet
    n["capgrow"], wcap = fleet(Z, h)
    jw = m.loc[("SW", "flat", .98, J)]; flat = wcap / jw.Xw * 10
    j8 = m.loc[("SW", "flat", .8, J)]; flat8 = wcap / j8.Xw * 10   # 80% design: flat load that the 2025 mainland fleet could serve
    n |= {"Xw80": rng(m.Xw.loc[("SW", "flat", .8)]), "Xw80j": f"{j8.Xw:.0f}", "windMW80": f"{round(flat8, -1):.0f}", "windTWh80": f"{flat8 * 8.76 / 1000:.1f}", "windGP80": f"{100 * flat8 * 8.76 / 1000 / GP_TWH_2025:.0f}"}
    n |= {"shareGPw": "", "spread_up": f"{np.ceil(100*(cost('SW','flat',.98).max()/cost('SW','flat',.98).min()-1)):.0f}", "st80": ("no storage" if m.E.loc[("SW", "flat", .8)].max() < 0.05 else f"up to {m.E.loc[('SW', 'flat', .8)].max():.0f} MWh of storage")}
    n |= {"windGW": f"{wcap/1000:.1f}", "windMW": f"{round(flat,-1):.0f}", "windshare": f"{100*flat/h.total_mwh['2025'].mean():.1f}"}
    # equalised settlement
    e = pd.read_csv(pathlib.Path(R) / "equalised.csv"); e = e[e.Q == 1]
    for k, (ld, mx) in ({"fs": ("flat", "solar"), "fw": ("flat", "wind")} | {SH[q] + "s": (q, "solar") for q in INDS} | {SH[q] + "w": (q, "wind") for q in INDS}).items():
        z = e[(e.load == ld) & (e.mix == mx)]; n |= {f"eq_{k}_h": rng(100 * z.hourly), f"eq_{k}_m": rng(100 * z.monthly)}
    # main results
    a0 = cost("SW", "flat", 0.0); f98, f90, f80, f100 = (cost("SW", "flat", q) for q in (.98, .9, .8, 1.0)); s98, s90, s100 = (cost("S", "flat", q) for q in (.98, .9, 1.0))
    pc = lambda x, b=a0: 100 * (x / b - 1)
    n |= {"a0_f": rng(a0, 1), "sc0_f": rng(100 * m.sc.loc[("SW", "flat", 0.0)].reindex(list(Y))), "d50_f": f"{(cost('SW','flat',.5)-a0).max():.1f}", "SW80": rng(f80), "SW90": rng(f90), "SW98": rng(f98), "SW100": rng(f100), "S90": rng(s90), "S98": rng(s98), "S100": rng(s100),
          "pSW80": rng(pc(f80)), "pSW90": rng(pc(f90)), "pSW98": rng(pc(f98)), "pSW98mid": f"{pc(f98).mean():.0f}", "pS98": rng(pc(s98)), "pS90": rng(pc(s90)), "l2SW": rng(f100 - f98), "l2S": rng(s100 - s98)}
    js = m.loc[("S", "flat", .98, J)]
    n |= {"Xs98": f"{jw.Xs:.0f}", "Xw98": f"{jw.Xw:.0f}", "gen98": f"{100*jw.gen:.0f}", "exc98": f"{100*jw.excess:.0f}", "E98": f"{jw.E:.0f}", "XsS98": f"{js.Xs:.0f}", "genS98": f"{100*js.gen:.0f}", "ES98": f"{js.E:.0f}",
          "E80max": f"{m.E.loc[('SW','flat',.8)].max():.2f}"}
    for ld, k in SH.items():
        b, c, e8 = (cost("SW", ld, q) for q in (0.0, .98, .8)); bs, cs = (cost("S", ld, q) for q in (0.0, .98))
        n |= {f"i98{k}": rng(c - b), f"pSW98{k}": rng(pc(c, b)), f"a0_{k}": rng(b, 1), f"c98{k}": rng(c), f"cS98{k}": rng(cs), f"iS98{k}": rng(cs - bs), f"pS98{k}": rng(pc(cs, bs)), f"p80{k}": rng(pc(e8, b)), f"c80{k}": rng(e8), f"spr{k}": f"{100*(c.max()/c.min()-1):.1f}", f"sprS{k}": f"{100*(cs.max()/cs.min()-1):.0f}",
              f"sc0{k}": rng(100 * m.sc.loc[("SW", ld, 0.0)].reindex(list(Y))), f"nt{k}": f"{100*night(ld):.0f}", f"j98{k}": f"{m.cost.loc[('SW', ld, .98, J)]:.0f}", f"jS98{k}": f"{m.cost.loc[('S', ld, .98, J)]:.0f}"}
    n["p80I"] = rng([pc(cost("SW", q, .8), cost("SW", q, 0.0)) for q in INDS]); n["sprI"] = rng([100 * (cost("SW", q, .98).max() / cost("SW", q, .98).min() - 1) for q in INDS], 1); n["i98I"] = rng([cost("SW", q, .98) - cost("SW", q, 0.0) for q in INDS]); n["iS98I"] = rng([cost("S", q, .98) - cost("S", q, 0.0) for q in INDS])
    at = summarise.atlas(d, pathlib.Path(I) / "hourly_2023_2025.csv.gz", pd.read_csv(pathlib.Path(R) / "equalised.csv")).set_index("load"); ai = at.drop(index="flat")
    lo_, hi_ = ai.night.idxmin(), ai.night.idxmax(); n["nind"] = len(ai)
    n |= {"atNlo": f"{100*ai.night.min():.0f}", "atNhi": f"{100*ai.night.max():.0f}", "atNloName": ai.industry[lo_].lower(), "atNhiName": ai.industry[hi_].lower()}
    for mn in ("SW", "S"):
        v = ai[f"inc_{mn}"]; n |= {f"atI{mn}": rng(v), f"atP{mn}": rng(ai[f"pct_{mn}"]), f"atC{mn}": rng(ai[f"c98_{mn}"]), f"atI{mn}min": f"{v.min():.0f}", f"atI{mn}max": f"{v.max():.0f}", f"atI{mn}lo": ai.industry[v.idxmin()].lower(), f"atI{mn}hi": ai.industry[v.idxmax()].lower(), f"atR{mn}": f"{np.corrcoef(ai.night, v)[0,1]:.2f}".replace("-", "−")}
    n |= {"atA0": rng(ai.a0_SW), "atSc0": rng(100 * ai.sc0), "atEqH": rng(100 * ai.eq_hourly), "atEqM": rng(100 * ai.eq_monthly), "atEqUp": str(int((ai.eq_monthly > ai.eq_hourly).sum())), "atEqGap": rng(100 * (ai.eq_monthly - ai.eq_hourly))}
    # measured weekly patterns (ten factories): increase from the annual claim to 98% under each pattern, against the same load with no weekly pattern
    fs = pd.read_csv(pathlib.Path(I) / "factory_summary.csv").set_index("factory"); ST = fs.index[fs.hol_over_work >= .75]; RD = fs.index[fs.hol_over_work < .75]
    ww = d[d.tag == "week"].pivot_table(index=["menu", "load", "we", "years"], columns="alpha", values="cost"); inc_w = (ww[.98] - ww[0.0]).rename("inc").reset_index()
    base = {(mn, ld): (cost(mn, ld, .98) - cost(mn, ld, 0.0)) for mn in ("S", "SW") for ld in LD}
    inc_w["base"] = [base[(r.menu, r.load)][r.years] if (r.menu, r.load) in base else np.nan for r in inc_w.itertuples()]
    for mn in ("S", "SW"):
        q = inc_w[(inc_w.menu == mn) & inc_w.load.isin(INDS)]
        n |= {f"wk{mn}": rng(q.inc), f"wk{mn}st": rng(q[q.we.isin(ST)].inc), f"wk{mn}rd": rng(q[q.we.isin(RD)].inc), f"wkd{mn}": rng(q.inc - q.base), f"wkd{mn}st": rng(q[q.we.isin(ST)].inc - q[q.we.isin(ST)].base), f"wkd{mn}rd": rng(q[q.we.isin(RD)].inc - q[q.we.isin(RD)].base)}
        for ld, fw, k in (("k24", ("Steel_1", "Steel_2"), "p"), ("k25", ("Forge_1", "Forge_2"), "m")):
            z = q[(q.load == ld) & q.we.isin(fw)]; n[f"wkm{mn}{k}"] = rng(z.inc); n[f"wkm{mn}{k}d"] = rng(z.inc - z.base)
        at_ = d[(d.tag == "atlas") & (d.menu == mn)].pivot_table(index=["load", "years"], columns="alpha", values="cost"); ab = (at_[.98] - at_[0.0])
        z = inc_w[(inc_w.menu == mn) & inc_w.load.isin(["k23", "k17"])]; n[f"wkx{mn}d"] = rng([r.inc - ab[(r.load, r.years)] for r in z.itertuples()])
    # day-to-day variation added to each factory's weekly pattern (block bootstrap of its working days)
    dl = d[d.tag == "daily"].pivot_table(index=["menu", "load", "we", "seed", "years"], columns="alpha", values="cost"); inc_d = (dl[.98] - dl[0.0]).rename("inc").reset_index()
    iw = inc_w.set_index(["menu", "load", "we", "years"]); inc_d["week"] = [iw.inc[(r.menu, r.load, r.we, r.years)] for r in inc_d.itertuples()]; inc_d["base"] = [base[(r.menu, r.load)][r.years] for r in inc_d.itertuples()]
    for mn in ("S", "SW"):
        q = inc_d[inc_d.menu == mn]; fm = (q.inc - q.week).groupby(q.we).mean()
        n |= {f"dyM{mn}st": rng(fm[ST], 1), f"dyM{mn}rd": rng(fm[RD], 1)}
        n |= {f"dy{mn}": rng(q.inc - q.week), f"dy{mn}st": rng(q[q.we.isin(ST)].inc - q[q.we.isin(ST)].week), f"dy{mn}rd": rng(q[q.we.isin(RD)].inc - q[q.we.isin(RD)].week),
              f"dyT{mn}": rng(q.inc), f"dyTd{mn}": rng(q.inc - q.base), f"dyTd{mn}st": rng(q[q.we.isin(ST)].inc - q[q.we.isin(ST)].base), f"dyTd{mn}rd": rng(q[q.we.isin(RD)].inc - q[q.we.isin(RD)].base)}
        for ld, fw, k in (("k24", ("Steel_1", "Steel_2"), "p"), ("k25", ("Forge_1", "Forge_2"), "m")):
            z = q[(q.load == ld) & q.we.isin(fw)]; n[f"dyTm{mn}{k}"] = rng(z.inc); n[f"dyTm{mn}{k}d"] = rng(z.inc - z.base)
    s12 = inc_d[inc_d.menu == "SW"].pivot_table(index=["load", "we", "years"], columns="seed", values="inc"); n["dySeed"] = f"{(s12[1] - s12[2]).abs().max():.1f}"
    n |= {"fsHst": rng(100 * fs.hol_over_work[ST]), "fsHrd": rng(100 * fs.hol_over_work[RD]), "fsSst": rng(100 * fs.sat_over_work[ST]), "fsSrd": rng(100 * fs.sat_over_work[RD]), "fsCV": rng(100 * fs.cv_daily_work),
          "fsNst": str(len(ST)), "fsNrd": str(len(RD)), "fsDays": rng(fs[["days_work", "days_sat", "days_hol"]].sum(axis=1)),
          "fsCVw": rng(100 * fs.cv_within_month), "fsLag": rng(fs.lag1_within_month, 2), "fsHmS2": rng(100 * fs.loc["Steel_2", ["hol_month_min", "hol_month_max"]]), "fsHmM2": rng(100 * fs.loc["Metal_2", ["hol_month_min", "hol_month_max"]])}
    t["factories"] = md([[f.replace("_", " "), f"{v.days_work:.0f}", f"{v.days_sat:.0f}", f"{v.days_hol:.0f}", f"{100*v.sat_over_work:.0f}", f"{100*v.hol_over_work:.0f}", f"{100*v.hol_month_min:.0f}--{100*v.hol_month_max:.0f}", f"{100*v.night_share_work:.0f}", f"{100*v.cv_within_month:.0f}", f"{v.lag1_within_month:.2f}"] for f, v in fs.iterrows()],
                        ["Factory", "Working days", "Saturdays", "Sundays and holidays", "Saturday use (%)", "Sunday and holiday use (%)", "Sunday and holiday use by month (%)", "Night use (%)", "Daily variation (%)", "Persistence"])
    rec = d[(d.tag == "instr") & (d.menu == "SW") & (d.instr == "rec") & (d.load == "flat")].set_index("years").cost.reindex(list(Y))
    rT = lambda mn, a: d[(d.tag == "instr_t") & (d.menu == mn) & np.isclose(d.alpha, a)].set_index("years").reindex(list(Y))   # RECs the only unbundled claim
    rT98 = rT("SW", .98).cost; sh_ = float((1 - (rT98 - rec) / (f98 - a0)).mean()); W_ = {1/4: "a quarter", 1/3: "a third", 3/8: "three eighths", 2/5: "two fifths", 1/2: "half", 3/5: "three fifths", 2/3: "two thirds"}
    rS = d[(d.tag == "instr") & (d.menu == "S") & (d.instr == "rec") & (d.load == "flat")].set_index("years").cost.reindex(list(Y))
    nc = lambda mn: d[(d.tag == "instr_nc") & (d.menu == mn)].set_index("years").sc.reindex(list(Y))
    n |= {"recT80": rng(rT("SW", .8).cost), "recT90": rng(rT("SW", .9).cost), "recT98": rng(rT98), "recT98S": rng(rT("S", .98).cost), "recT80S": rng(rT("S", .8).cost),
          "dRec80": rng(rT("SW", .8).cost - f80), "dRec98": rng(rT98 - f98), "i98recS": rng(rT("S", .98).cost - rS), "pS98rec": rng(pc(rT("S", .98).cost, rS)),
          "recNC": rng(100 * nc("SW")), "recNCS": rng(100 * nc("S"))}
    n |= {"rec_f": rng(rec), "i98rec": rng(rT98 - rec), "pSW98rec": rng(pc(rT98, rec)), "pSW98recM": f"{pc(rT98, rec).mean():.0f}", "shareGP": f"{100*sh_:.0f}", "shareGPw": W_[min(W_, key=lambda q: abs(q - sh_))],
          "pS98mid": f"{pc(s98).mean():.0f}", "pS80": rng(pc(cost("S", "flat", .8)))}
    sh = summarise.shortfall(pathlib.Path(I) / "solar_daily_2017_2025.csv"); x = sh[(sh.area == "South Jeolla") & (sh.days == 7)].set_index("year").ratio
    n |= {"w23": f"{100*x[2023]:.0f}", "w24": f"{100*x[2024]:.0f}", "w25": f"{100*x[2025]:.0f}", "w25rank": int((x > x[2025]).sum() + 1)}
    n |= {f"S98y{y[2:]}": f"{s98[y]:.0f}" for y in Y} | {"S100y25": f"{s100['2025']:.0f}", "S100hi": rng(s100[["2023", "2024"]])}
    o = lambda mn, a, dy, oy, k="rule": 100 * m.loc[(mn, "flat", a, dy)][f"oos_{k}_{oy}"]
    off = [o("SW", .98, i, j) for i in Y for j in Y if i != j]
    n |= {"o25S23": f"{o('S',.98,'2025','2023'):.1f}", "o25S24": f"{o('S',.98,'2025','2024'):.1f}", "oSWlo": f"{min(off):.1f}", "oSWhi": f"{max(off):.1f}", "spreadSW": f"{100*(f98.max()/f98.min()-1):.1f}%"}
    n |= {"SW98j": f"{jw.cost:.0f}", "jSW": f"{100*(jw.cost/f98.mean()-1):.1f}%", "S98j": f"{js.cost:.0f}", "jS": f"{100*(js.cost/s98.mean()-1):.1f}"}
    z = m[(m.index.get_level_values("alpha") == .98) & (m.index.get_level_values("years") != J)]
    n["rulemax"] = f"{max(100*(z[f'oos_pf_{y}']-z[f'oos_rule_{y}']).max() for y in Y):.2f}"
    A = (.8, .9, .98, 1.0); M = ("S", "SW")
    nx, rx = ({q: tagged("settle", q, .98, settle=k) for q in M} for k in ("none", "smprec")); lo, hi = ({q: tagged(k, q, .98) for q in M} for k in ("ess_low", "ess_high"))
    n |= {"noexSW": rng(nx["SW"]), "noexS": rng(nx["S"]), "recexSW": rng(rx["SW"]), "recexS": rng(rx["S"]), "exgapSW": rng(nx["SW"] - rx["SW"]), "essgapSW": rng(hi["SW"] - lo["SW"]), "esslS": rng(lo["S"]), "esslSW": rng(lo["SW"]),
          "retmax": f"{max((tagged('settle',q,k,settle='none')-tagged('settle',q,k,settle='retain')).max() for q in M for k in A):.1f}"}
    mr_ = cost("SW", "flat", .98) - rx["SW"]; rt_ = float(mr_.mean() / (hi["SW"] - lo["SW"]).mean()); PH = {1/2: "about half as much", 3/5: "about three fifths as much", 2/3: "about two thirds as much", 3/4: "about three quarters as much", 1.0: "about as much"}
    n |= {"mrgapSW": rng(mr_), "exessw": PH[min(PH, key=lambda q: abs(q - rt_))], "exessr": f"{rt_:.2f}"}
    n |= {"pnxSW": rng(pc(nx["SW"], tagged("settle", "SW", 0.0, settle="none"))), "prxSW": rng(pc(rx["SW"], tagged("settle", "SW", 0.0, settle="smprec")))}
    n |= {"prxM": f"{pc(rx['SW'], tagged('settle', 'SW', 0.0, settle='smprec')).mean():.0f}", "pnxM": f"{pc(nx['SW'], tagged('settle', 'SW', 0.0, settle='none')).mean():.0f}"}
    # share of solar output (the bulk of excess) produced when SMP plus REC is at or above the contract price, 2025 price level
    hit = (h.smp25 + pr["recspot"]) >= pr["p_sol"]; n["capshare"] = f"{100*(h.sol_jeonnam[hit].sum()/h.sol_jeonnam.sum()):.0f}"
    hw = (h.smp25 + pr["recspot"]) >= pr["p_wind"]; n["capshareW"] = f"{100*(h.wind[hw].sum()/h.wind.sum()):.0f}"
    cs = d[d.tag == "capsplit"]; n["csmax"] = f"{max(abs(float(r.cost) - float(cost('SW', 'flat', r.alpha)[r.years])) for _, r in cs.iterrows()):.2f}"; n["mvyears"] = [round(float((h.smp[y]*h.sol_jeonnam[y]).sum()/h.sol_jeonnam[y].sum()+P["rec_spot"][y]),1) for y in Y]
    n |= {"ngSW80": rng(tagged("recog", "SW", .8, f="none") - f80), "ngSW98": rng(tagged("recog", "SW", .98, f="none") - f98), "ngS98": rng(tagged("recog", "S", .98, f="none") - s98),
          "allmax": f"{max((cost(q,'flat',k)-tagged('recog',q,k,f='all')).max() for q in M for k in (.8,.9,.95,.98)):.1f}",
          "netSW": rng(f98 - tagged("net_off", "SW", .98)), "netS": rng(s98 - tagged("net_off", "S", .98)), "solloS": rng(tagged("sol-20", "S", .98)), "solloSW": rng(tagged("sol-20", "SW", .98))}
    wc = d[(d.tag == "windcap") & (d.alpha == .98)].groupby("wcap").cost.mean()
    for i, c in enumerate((2.5, 10.0, 20.0), 1): n |= {f"cap{i}": f"{c:g}", f"wc{i}": f"{wc[c]:.0f}"}
    rg = d[(d.tag == "region") & (d.alpha == .98)]
    sgn = lambda v: f"{min(v):+.0f}% to {max(v):+.0f}%".replace("-", "−")
    n |= {"regS": sgn([100 * (r.cost / s98[r.years] - 1) for _, r in rg[rg.menu == "S"].iterrows()]), "regSW": sgn([100 * (r.cost / f98[r.years] - 1) for _, r in rg[rg.menu == "SW"].iterrows()])}
    n |= {"mvlo": f"{min(n['mvyears']):.0f}", "mvhi": f"{max(n['mvyears']):.0f}", "solhiS": rng(tagged("sol+20", "S", .98)), "solhiSW": rng(tagged("sol+20", "SW", .98))}
    for y in ("2023", "2024"):
        for k, q in (("a", 0.0), ("h", .98)): n[f"act{y[2:]}{k}"] = f"{tagged('actual','SW',q,load='flat')[y]:.0f}"
    hz = h[~((h.index.month == 2) & (h.index.day == 29))]; L_ = model.BASE["loss"]; hs = []
    for y in Y:
        r_ = m.loc[("SW", "flat", .8, y)]; z = hz.loc[y]; assert r_.E < 1e-6
        g_ = (1 - L_) * (r_.Xs * z.sol_jeonnam + r_.Xw * z.wind); ld_ = z.load_flat; u_ = np.minimum(g_, ld_); gr_ = ld_ - u_; s_ = (u_ + z.f_nuc * gr_) / ld_
        sc_ = 1 - ((1 - z.f_nuc) * gr_).sum() / ld_.sum(); assert abs(sc_ - r_.sc) < 1e-4 and abs(u_.sum() / ld_.sum() - r_.used) < 1e-4, (y, sc_, r_.sc)
        hs.append((100 * u_.sum() / ld_.sum(), 100 * (s_ < .8).mean(), 100 * (s_ < .5).mean()))
    hs = np.array(hs); n |= {"h80ppa": rng(hs[:, 0]), "h80lt80": rng(hs[:, 1]), "h80lt50": rng(hs[:, 2])}
    gp_ = summarise.tables(d)["claim_price"]; G = lambda ld, p, k: gp_[(gp_.load == ld) & np.isclose(gp_.claim_price, p)].set_index("years")[k].reindex(list(Y))
    for p_ in (20.0, 25.0, 30.0, 40.0, 50.0, 60.0):
        n |= {f"g{p_:.0f}sc": rng(100 * G("flat", p_, "sc")), f"g{p_:.0f}u": rng(100 * G("flat", p_, "used")), f"g{p_:.0f}c": rng(G("flat", p_, "cost"))}
    n |= {"recsc": rng(100 * G("flat", 76.301, "sc")), "recu": rng(100 * G("flat", 76.301, "used")), "gpu": rng(100 * G("flat", 10.322, "used"))}
    n |= {f"recsc{SH[q]}": rng(100 * G(q, 76.301, "sc")) for q in INDS} | {f"g30sc{SH[q]}": rng(100 * G(q, 30.0, "sc")) for q in INDS}; n["recscI"] = rng([100 * G(q, 76.301, "sc") for q in INDS]); n["gpscI"] = rng([100 * G(q, 10.322, "sc") for q in INDS])
    r = [[LD[ld], f"{p_:g}"] + [rng(G(ld, p_, "cost"), 1), rng(100 * G(ld, p_, "sc"), 1), rng(100 * G(ld, p_, "used"), 1), rng(G(ld, p_, "Xs"), 1), rng(G(ld, p_, "Xw").abs(), 1)] for ld in LD for p_ in sorted(gp_.claim_price.unique())]
    t["claim"] = md(r, ["Load", "Claim price (KRW/kWh)", "Cost (KRW/kWh)", "Hourly score (%)", "Demand met by PPAs (%)", "Solar MW", "Wind MW"])
    for y in ("2023", "2024"): n[f"actp{y[2:]}"] = f"{pc(tagged('actual','SW',.98,load='flat'), tagged('actual','SW',0.0,load='flat'))[y]:.0f}"; n[f"acti{y[2:]}"] = f"{(tagged('actual','SW',.98,load='flat') - tagged('actual','SW',0.0,load='flat'))[y]:.0f}"
    # revised results and policy implications: cost per percentage point, solar-only grades, repricing against grading, wind entry,
    # grid-credit form, scores of 80% designs in other years, wind price, wind limits at 70% and 80%, equalisation gap by industry
    mf = lambda mn, a: cost(mn, "flat", a).mean()
    n |= {"mc7080": f"{(mf('SW', .8) - mf('SW', .7)) / 10:.1f}", "mc9598": f"{(mf('SW', .98) - mf('SW', .95)) / 3:.1f}", "mc99100": f"{mf('SW', 1.0) - mf('SW', .99):.0f}",
          "S60": rng(cost("S", "flat", .6)), "pS60": rng(pc(cost("S", "flat", .6))), "pS70": rng(pc(cost("S", "flat", .7))), "S80m": f"{mf('S', .8):.0f}", "SW80m": f"{mf('SW', .8):.0f}"}
    n |= {"recc": rng(G("flat", pr["rec"], "cost")), "recunb": rng((1 - G("flat", pr["rec"], "used")) * pr["rec"])}
    rs = d[(d.tag == "instr") & (d.menu == "S") & (d.instr == "rec") & (d.load == "flat")].set_index("years").reindex(list(Y)); n |= {"recSc": rng(rs.cost), "recSsc": rng(100 * rs.sc)}
    wz = gp_.groupby("claim_price").Xw.apply(lambda v: bool((v.abs() > .01).all())); w0 = gp_.groupby("claim_price").Xw.apply(lambda v: bool((v.abs() <= .01).all()))
    n |= {"wEnterLo": f"{max(p_ for p_, z in w0.items() if z):g}", "wEnterHi": f"{min(p_ for p_, z in wz.items() if z):g}"}
    n |= {"ngS80": rng(tagged("recog", "S", .8, f="none") - cost("S", "flat", .8)),
          "avgmax": f"{max((tagged('recog', q, k, f='nucavg') - cost(q, 'flat', k)).abs().max() for q in M for k in (.8, .9, .95, .98, 1.0)):.1f}"}
    o8 = m[(m.index.get_level_values("alpha") == .8) & (m.index.get_level_values("years") != J)]; n["oos80"] = rng(100 * o8[[f"oos_pf_{y}" for y in Y]].values, 1)
    n["winhiSW"] = rng(tagged("win+20", "SW", .98))
    wl = d[d.tag == "windcap"]
    for a_, k_ in ((.7, "70"), (.8, "80")):
        for i, c in enumerate((2.5, 10.0, 20.0), 1):
            z = wl[(wl.wcap == c) & np.isclose(wl.alpha, a_)].set_index("years").cost.reindex(list(Y)); n |= {f"wc{k_}_{i}": f"{z.mean():.0f}", f"pwc{k_}_{i}": rng(pc(z))}
    gap = 100 * (ai.eq_monthly - ai.eq_hourly); top = ai.inc_SW.nlargest(3).index
    n |= {"atRgap": f"{np.corrcoef(gap, ai.inc_SW)[0, 1]:.2f}", "gapLo": f"{gap[ai.inc_SW.idxmin()]:.0f}", "gapLoName": ai.industry[ai.inc_SW.idxmin()].lower(), "gapTop3": rng(gap[top]), "gapTop3Names": ", ".join(ai.industry[top].str.lower())}
    revision(n, t, d, m, cost, R, I, inc_w, ST, RD, fs, pc, f98, s98, rx)
    # tables
    al = (0.0, .5, .7, .8, .9, .95, .98, 1.0); r = []
    for q in al:
        a1, b1 = m.loc[("S", "flat", q, J)], m.loc[("SW", "flat", q, J)]; num = lambda v: f"{abs(v):.0f}"
        nn = lambda mn: rng(cost(mn, "flat", q)) if q == 0 else rng(tagged("recog", mn, q, f="none"))
        r.append([f"{100*q:.0f}%" if q else "None", rng(cost("S", "flat", q)), num(a1.cost), rng(cost("SW", "flat", q)), num(b1.cost), nn("S"), nn("SW")])
    t["t2"] = md(r, ["Target", "Solar: single years", "Solar: joint", "Solar and wind: single years", "Solar and wind: joint", "No nuclear credit: solar", "No nuclear credit: solar and wind"])
    u = rep["annual"]; row = lambda nm, f: [nm] + [f(u[y]) for y in Y]
    t["annual"] = md([row("Total market generation (TWh)", lambda k: f"{k['total_TWh']:.1f}"), row("Nuclear generation (TWh)", lambda k: f"{k['nuclear_TWh']:.1f}"), row("Carbon-free generation (TWh)", lambda k: f"{k['cfe_TWh']:.1f}"), row("Mean nuclear fraction (%)", lambda k: f"{100*k['nuc_share']:.1f}"),
                     row("Solar capacity factor (%)", lambda k: f"{100*k['solar_cf']:.2f}"), row("Wind capacity factor (%)", lambda k: f"{100*k['wind_cf']:.2f}"), ["Solar output removed in dark hours (%)"] + [f"{100*rep['dark_share'][y]:.1f}" for y in Y],
                     row("Mean SMP (KRW/kWh)", lambda k: f"{k['smp']:.1f}"), row("Mean retail price, flat load (KRW/kWh)", lambda k: f"{k['tariff_III']:.1f}")], ["Quantity", *Y])
    av = sorted(m.index.get_level_values("alpha").unique()); pa = lambda q: f"{100*q:.0f}%" if q else "Annual claim"
    r = []
    for ld in LD:
        for q in av:
            if (("S", ld, q, J) in m.index): r.append([LD[ld], pa(q)] + [f"{m.cost.loc[(mn,ld,q,y)]:.1f}" for mn in M for y in (*Y, J)])
    t["cost_main"] = md(r, ["Load", "Target", "S 2023", "S 2024", "S 2025", "S joint", "SW 2023", "SW 2024", "SW 2025", "SW joint"])
    r = []
    for mn in M:
        for q in av:
            k = m.loc[(mn, "flat", q, J)]; r.append([MN[mn], pa(q)] + [f"{abs(v):.0f}" for v in (k.Xs, k.Xw, k.E, 100 * k.gen, 100 * k.excess, 100 * k.grid)] + [f"{k.cost:.1f}"])
    t["portfolio"] = md(r, ["Supply", "Target", "Solar MW", "Wind MW", "Storage MWh", "Generation", "Excess", "Grid", "Cost"])
    r = []
    for mn in M:
        for ld in LD:
            for y in (*Y, J):
                k = m.loc[(mn, ld, .98, y)]; f = lambda v: "--" if v is None or pd.isna(v) else f"{100*v:.2f}"
                r.append([MN[mn], LD[ld], "Joint" if y == J else y] + [f(k[f"oos_pf_{z}"]) for z in Y] + [f(k[f"oos_rule_{z}"]) for z in Y])
    t["oos98"] = md(r, ["Supply", "Load", "Design", *[f"Foresight {y}" for y in Y], *[f"Rule {y}" for y in Y]])
    r = [[MN[mn], LD[ld], pa(q)] + [f"{v:.1f}" for v in tagged("actual", mn, q, load=ld)] for mn in M for ld in LD for q in (0.0, .9, .98, 1.0)]; t["actual"] = md(r, ["Supply", "Load", "Target", *Y])
    nm = {"main": "Main case", "ess_low": "Storage at 177,778 KRW/kWh", "ess_high": "Storage at 613,786 KRW/kWh", "fom0": "No fixed storage costs", "eta75": "Round-trip efficiency 75%", "dur4": "Charge and discharge limit E/4, power not costed", "dur8": "Charge and discharge limit E/8, power not costed", "rate7": "Discount rate 7%",
          "sol-20": "Solar price −20%", "sol+20": "Solar price +20%", "win-20": "Wind price −20%", "win+20": "Wind price +20%", "net_off": "No charge on excess capacity", "net_full": "Basic charge on all contracted capacity"}
    val = lambda k, mn, q: (rng(cost(mn, "flat", q), 1) if k == "main" else rng(tagged(k, mn, q), 1)) if not (k.startswith("win") and mn == "S") else "--"
    t["sens"] = md([[nm[k]] + [val(k, mn, q) for mn in M for q in (.9, .98)] for k in nm], ["Case", "Solar, 90%", "Solar, 98%", "Solar and wind, 90%", "Solar and wind, 98%"])
    fn = {"none": "No credit", "nuc": "Nuclear fraction (main)", "nucavg": "Mean nuclear fraction", "all": "All carbon-free generation"}; q5 = (.8, .9, .95, .98, 1.0)
    t["recog"] = md([[MN[mn], fn[f]] + [rng(cost(mn, "flat", q) if f == "nuc" else tagged("recog", mn, q, f=f), 1) for q in q5] for mn in M for f in fn], ["Supply", "Grid credit", "80%", "90%", "95%", "98%", "100%"])
    sn = {"none": "No payment", "retain": "No payment, attributes retained", "smp": "SMP, capped (main)", "smprec": "SMP plus REC, capped by technology"}; q6 = (0.0, .8, .9, .98, 1.0)
    t["settle"] = md([[MN[mn], sn[f]] + [rng(cost(mn, "flat", q) if f == "smp" else tagged("settle", mn, q, settle=f), 1) for q in q6] for mn in M for f in sn], ["Supply", "Excess generation", "Annual claim", "80%", "90%", "98%", "100%"])
    inn = {"gp": "Green Premium and RECs", "rec": "RECs only", "none": "No unbundled instrument"}; r = []
    for mn in M:
        for ld in LD:
            c_ = []
            for f in inn:
                k = m.loc[(mn, ld, 0.0)].reindex(list(Y)) if f == "gp" else d[(d.tag == "instr") & (d.menu == mn) & (d.instr == f) & (d.load == ld)].set_index("years").reindex(list(Y)); c_.append(f"{rng(k.cost)} ({rng(100*k.sc)})")
            r.append([MN[mn], LD[ld]] + c_)
    t["instr"] = md(r, ["Supply", "Load", *inn.values()])
    t["t3"] = md([[LD[ld], f"{100*night(ld):.0f}", rng(cost("SW", ld, 0.0)), rng(cost("SW", ld, .8)), rng(cost("SW", ld, .98)), rng(cost("SW", ld, .98) - cost("SW", ld, 0.0)), rng(cost("S", ld, .98)), rng(cost("S", ld, .98) - cost("S", ld, 0.0))] for ld in LD],
                 ["Load", "Night use (%)", "Annual claim", "80%, solar and wind", "98%, solar and wind", "Increase", "98%, solar", "Increase"])
    z_ = at.sort_values("night"); t["atlas"] = md([[v.ksic, v.industry, f"{100*v.night:.1f}", f"{v.a0_SW:.1f}", f"{v.c90_SW:.1f}", f"{v.c98_SW:.1f}", f"{v.inc_SW:.1f}", f"{v.c98_S:.1f}", f"{v.inc_S:.1f}", f"{100*v.eq_hourly:.1f}", f"{100*v.eq_monthly:.1f}"] for v in z_.itertuples()],
                 ["Code", "Industry", "Night use (%)", "Annual claim", "90%, SW", "98%, SW", "Increase, SW", "98%, S", "Increase, S", "Solar, hourly (%)", "Solar, monthly (%)"])
    r = []
    for mn in M:
        r.append([MN[mn], "Same every day"] + [rng(base[(mn, ld)], 0) for ld in LD])
        for f in fs.index:
            r.append([MN[mn], f.replace("_", " ")] + [rng(inc_w[(inc_w.menu == mn) & (inc_w.load == ld) & (inc_w.we == f)].inc, 0) for ld in LD])
    t["week"] = md(r, ["Supply", "Weekly pattern", *LD.values()])
    r = []
    for mn in M:
        for f in fs.index:
            q = inc_d[(inc_d.menu == mn) & (inc_d.we == f)]
            r.append([MN[mn], f.replace("_", " ")] + [rng(q[q.load == ld].inc, 0) for ld in INDS] + [rng(q.inc - q.week, 0)])
    t["daily"] = md(r, ["Supply", "Factory", *[LD[q] for q in INDS], "Added by daily variation"])
    w_ = d[d.tag == "windcap"]; caps = sorted(w_.wcap.unique())
    t["windcap"] = md([[f"{100*q:.0f}%", y] + [f"{w_[(w_.wcap == c) & np.isclose(w_.alpha, q)].set_index('years').cost[y]:.1f}" for c in caps] + [f"{cost('SW', 'flat', q)[y]:.1f}"] for q in (.7, .8, .9, .98, 1.0) for y in Y],
                      ["Target", "Weather year", *[f"{c:g}" for c in caps], "No limit"])
    rn = {"jeonnam": "South Jeolla (main)", "jeonbuk": "North Jeolla", "chungnam": "South Chungcheong", "gyeongbuk": "North Gyeongsang", "gyeongnam": "South Gyeongsang", "gyeonggi": "Gyeonggi", "gangwon": "Gangwon"}
    t["region"] = md([[rn[k]] + [rng(cost(mn, "flat", q) if k == "jeonnam" else tagged("region", mn, q, sol=k), 1) for mn in M for q in (.9, .98)] for k in rn], ["Province", "Solar, 90%", "Solar, 98%", "Solar and wind, 90%", "Solar and wind, 98%"])
    mx = {"solar": "Solar", "wind": "Wind", "half": "Half each"}
    t["equal"] = md([[LD[ld], mx[k]] + [rng(100 * e[(e.load == ld) & (e.mix == k)][v], 1) for v in ("hourly", "monthly", "annual")] for ld in LD for k in mx], ["Load", "Contract", "Hourly", "Monthly averaging", "Annual averaging"])
    pv = sh.pivot_table(index="year", columns=["area", "days"], values="ratio"); t["short"] = md([[y] + [f"{pv.loc[y,(ar,k)]:.2f}" for ar in ("South Jeolla", "Mainland") for k in (3, 7, 14)] for y in pv.index], ["Year", *[f"{ar}, {k} days" for ar in ("South Jeolla", "Mainland") for k in (3, 7, 14)]])
    O = pathlib.Path(O); O.mkdir(parents=True, exist_ok=True)
    (O / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1), encoding="utf-8"); (O / "mdtables.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    return n, t


def revision(n, t, d, m, cost, R, I, inc_w, ST, RD, fs, pc, f98, s98, rx):
    """Numbers and tables for the round-1 revision checks (revision.py, weather_history.py)."""
    R = pathlib.Path(R); rv = pd.DataFrame([json.loads(q) for q in (R / "revision.jsonl").read_text().splitlines()])
    assert (rv.status == "Optimal").all(), rv[rv.status != "Optimal"][["tag", "dopt", "popt"]]
    o = rv.dopt.map(json.loads); p_ = rv.popt.map(json.loads)
    rv["load"] = o.map(lambda q: q.get("load", "flat")); rv["menu"] = p_.map(lambda q: "SW" if q.get("wind") else "S"); rv["we"] = o.map(lambda q: q.get("we")); rv["seed"] = o.map(lambda q: q.get("seed"))
    r0 = pd.read_csv(R / "rule0.csv"); r0["menu"] = r0.popt.map(lambda q: "SW" if json.loads(q).get("wind") else "S"); oo = r0.dopt.map(json.loads)
    r0["load"] = oo.map(lambda q: q.get("load", "flat")); r0["we"] = oo.map(lambda q: q.get("we")); r0["seed"] = oo.map(lambda q: q.get("seed"))
    n["njobs"] = f"{len(d) + len(rv):,}"
    sci = lambda v: "{:.0f} × 10^{:d}^".format(*(lambda e: (np.ceil(v / 10.0 ** e), e))(int(np.floor(np.log10(v))))).replace("^-", "^−")
    for k, c_ in (("maxgap", "gap"), ("maxviol", "viol"), ("maxstat", "stat")):
        n[k] = sci(max(d[c_].max(), rv[c_].max()))
    n["maxrecon"] = sci(max(d.recon.abs().max(), rv.recon.abs().max()))
    sg = lambda v, k=1: (f"{min(v):+.{k}f} to {max(v):+.{k}f}" if f"{min(v):.{k}f}" != f"{max(v):.{k}f}" else f"{min(v):+.{k}f}").replace("-", "−")
    # credit capped at the value of own use: rule-consistent cost of that design against the uncapped optimum
    c = rv[rv.tag == "r2_cap"].copy(); c["lp"] = [m.cost.loc[(r.menu, r.load, r.alpha, r.years)] for r in c.itertuples()]
    c["dev"] = c.cost_rule - c.lp; c["dcap"] = c.cost - c.lp; c["dsc"] = [100 * (min(a) - min(b)) for a, b in zip(c.score_rule, c.score)]
    n |= {"capdev": f"{c.dev.max():.1f}", "capdevmin": f"{c.dev.min():.2f}", "capshift": f"{100*c['shift'].max():.1f}"}
    k = c[(c.load == "flat") & (c.years == "2024") & (c.alpha == .98)].set_index("menu"); n |= {"pkin": f"{k.peak_intake['SW']:.0f}", "pkinS": f"{k.peak_intake['S']:.0f}"}
    t["capcheck"] = md([[MN[mn], LD[ld]] + [f"{c[(c.menu==mn)&(c.load==ld)&(c.alpha==a)].dev.max():.2f}" for a in (.8, .9, .95, .98, 1.0)] + [f"{c[(c.menu==mn)&(c.load==ld)].dsc.max():.2f}"] for mn in ("S", "SW") for ld in LD],
                       ["Supply", "Load", "80%", "90%", "95%", "98%", "100%", "Score gain (pp)"])
    # annual claims: linear programme against the hourly supply rule
    d0 = summarise.load(R, rule=False); q0 = d0[(d0.tag == "main") & (d0.alpha == 0.0)].set_index(["menu", "load", "years"]); q1 = d[(d.tag == "main") & (d.alpha == 0.0)].set_index(["menu", "load", "years"])
    t["rule0"] = md([[MN[mn], LD[ld], "Joint" if y == J else y, f"{q0.cost[(mn,ld,y)]:.2f}", f"{q1.cost[(mn,ld,y)]:.2f}", f"{100*q0.sc[(mn,ld,y)]:.1f}", f"{100*q1.sc[(mn,ld,y)]:.1f}", f"{q0.Xs[(mn,ld,y)]:.1f}", f"{q1.Xs[(mn,ld,y)]:.1f}", f"{abs(q1.Xw[(mn,ld,y)]):.1f}"]
                     for mn in ("S", "SW") for ld in LD for y in (*Y, J)], ["Supply", "Load", "Years", "Cost, LP", "Cost, rule", "Score, LP (%)", "Score, rule (%)", "Solar MW, LP", "Solar MW, rule", "Wind MW, rule"])
    dd = d[d.alpha == 0.0]; dd0 = d0.set_index("key").loc[dd.key]
    n |= {"r0dc": f"{(dd.cost.values - dd0.cost.values).max():.2f}", "r0ds": f"{100*(dd.sc.values - dd0.sc.values).max():.1f}"}
    ix = q1.index; n |= {"r0dcM": rng((q1.cost - q0.cost.reindex(ix)).values, 2), "r0dsM": sg((100 * (q1.sc - q0.sc.reindex(ix))).values)}
    # storage at the generator, prices, seasonal demand, provincial wind (2024 unless stated)
    base = lambda mn, ld, a, y="2024": m.cost.loc[(mn, ld, a, y)]
    g = rv[rv.tag == "r2_gen"]; g = g.assign(dc=[r.cost - base(r.menu, r.load, r.alpha) for r in g.itertuples()])
    n["genD"] = rng(g[g.alpha == .98].dc, 1); n["genDflat"] = rng(g[(g.alpha == .98) & (g.load == "flat")].dc, 1)
    a0 = lambda mn, tag: float(r0[(r0.tag == tag) & (r0.menu == mn)].cost.iloc[0])
    def inc(tag, mn, a=.98):
        v = float(rv[(rv.tag == tag) & (rv.menu == mn) & (rv.alpha == a)].cost.iloc[0]); return (v - a0(mn, tag)) - (base(mn, "flat", a) - base(mn, "flat", 0.0))
    for k, (u, w) in {"smpI": ("r2_smp+20", "r2_smp-20"), "tarI": ("r2_tar+10", "r2_tar-10"), "seaI": ("r2_season+10", "r2_season-10")}.items():
        n[k] = sg([inc(u, "SW"), inc(w, "SW")]); n[k + "S"] = sg([inc(u, "S"), inc(w, "S")])
    smp_ = json.loads((pathlib.Path(I) / "input_report.json").read_text())["annual"]["2025"]["smp"]   # every year's SMP is scaled to this mean
    ex = lambda mn: [abs(float(rv[(rv.tag == k) & (rv.menu == mn) & (rv.alpha == .98) & (rv.load == "flat")].cost.iloc[0]) - base(mn, "flat", .98)) / (.2 * smp_) for k in ("r2_smp+20", "r2_smp-20")]
    n |= {"smpxSW": rng(ex("SW"), 1), "smpxS": rng(ex("S"), 1), "smpxSW2": rng(ex("SW"), 2), "smpxS2": rng(ex("S"), 2)}
    wr = rv[rv.tag == "r2_windreg"]; n |= {"wregSW": rng(wr[wr.alpha == .98].cost), "f98y23": f"{base('SW','flat',.98,'2023'):.0f}"}
    rows = []
    for nm, tag in (("Storage at the generator", "r2_gen"), ("SMP +20%", "r2_smp+20"), ("SMP −20%", "r2_smp-20"), ("Retail tariff +10%", "r2_tar+10"), ("Retail tariff −10%", "r2_tar-10"), ("Seasonal demand swing +10%", "r2_season+10"), ("Seasonal demand swing −10%", "r2_season-10")):
        for mn in ("S", "SW"):
            z = rv[(rv.tag == tag) & (rv.menu == mn) & (rv.load == "flat")].set_index("alpha").cost
            c0 = a0(mn, tag) if tag != "r2_gen" else base(mn, "flat", 0.0)
            rows.append([nm, MN[mn], f"{c0:.1f}"] + [f"{z[a]:.1f}" for a in (.8, .9, .98, 1.0)] + [f"{z[.98]-c0:.1f}"])
    for mn in ("S", "SW"):
        rows.append(["Main case, 2024", MN[mn], f"{base(mn,'flat',0.0):.1f}"] + [f"{base(mn,'flat',a):.1f}" for a in (.8, .9, .98, 1.0)] + [f"{base(mn,'flat',.98)-base(mn,'flat',0.0):.1f}"])
    for rg, nm in (("gangwon", "Gangwon wind, 2023"), ("gyeongbuk", "North Gyeongsang wind, 2023")):
        z = wr[wr.dopt.str.contains(rg)].set_index("alpha").cost; rows.append([nm, MN["SW"], f"{base('SW','flat',0.0,'2023'):.1f}"] + [f"{z[a]:.1f}" for a in (.8, .9, .98, 1.0)] + [f"{z[.98]-base('SW','flat',0.0,'2023'):.1f}"])
    rows.append(["Mainland wind, 2023 (main)", MN["SW"], f"{base('SW','flat',0.0,'2023'):.1f}"] + [f"{base('SW','flat',a,'2023'):.1f}" for a in (.8, .9, .98, 1.0)] + [f"{base('SW','flat',.98,'2023')-base('SW','flat',0.0,'2023'):.1f}"])
    t["revsens"] = md(rows, ["Case", "Supply", "Annual claim", "80%", "90%", "98%", "100%", "Increase to 98%"])
    # no credit for nuclear generation, industry loads
    nn = rv[rv.tag == "r2_nonuc"]; z = nn[(nn.menu == "SW") & (nn.alpha == .8)]
    nf = d[(d.tag == "recog") & (d.f == "none") & (d.load == "flat") & (d.alpha == .8)]
    n["p80fnn"] = rng([pc(r.cost, m.cost.loc[(r.menu, "flat", 0.0, r.years)]) for r in nf[nf.menu == "SW"].itertuples()])
    n["p80fnnS"] = rng([pc(r.cost, m.cost.loc[(r.menu, "flat", 0.0, r.years)]) for r in nf[nf.menu == "S"].itertuples()])
    n["p80Inn"] = rng([pc(r.cost, m.cost.loc[("SW", r.load, 0.0, r.years)]) for r in z.itertuples()])
    n["p98Inn"] = rng([pc(r.cost, m.cost.loc[("SW", r.load, 0.0, r.years)]) for r in nn[(nn.menu == "SW") & (nn.alpha == .98)].itertuples()])
    # day-to-day variation, primary metals 2024, 20 draws per plant (common random numbers)
    wk = inc_w.set_index(["menu", "load", "we", "years"]).inc; rows = []; agg = {}
    for tag in ("r2_boot", "r2_noaug"):
        lp_ = rv[rv.tag == tag].set_index(["menu", "we", "seed"]).cost; ru = r0[r0.tag == tag].set_index(["menu", "we", "seed"]).cost
        z = (lp_ - ru.reindex(lp_.index)).rename("inc").reset_index(); z["add"] = [r.inc - wk[(r.menu, "k24", r.we, "2024")] for r in z.itertuples()]; agg[tag] = z
    b = agg["r2_boot"].groupby(["menu", "we"])["add"].agg(["mean", "std", "count", lambda v: np.percentile(v, 5), lambda v: np.percentile(v, 95)]); b.columns = ["mean", "sd", "n", "p5", "p95"]; b["se"] = b.sd / np.sqrt(b.n)
    na = agg["r2_noaug"].groupby(["menu", "we"])["add"].mean()
    n |= {"bMSWst": rng(b.loc["SW"].loc[list(ST), "mean"], 1), "bMSWrd": rng(b.loc["SW"].loc[list(RD), "mean"], 1), "bSE": f"{b.loc['SW'].se.max():.1f}", "bNA": rng(na.loc["SW"], 1), "bMSW": rng(b.loc["SW"]["mean"], 1),
          "bMS": rng(b.loc["S"]["mean"], 1), "bN": f"{int(b.n.min())}"}
    t["boot"] = md([[MN[mn], f.replace("_", " ")] + [f"{b.loc[(mn,f),'mean']:.1f}", f"{b.loc[(mn,f),'se']:.1f}", f"{b.loc[(mn,f),'p5']:.1f} to {b.loc[(mn,f),'p95']:.1f}".replace("-", "−"), f"{na[(mn,f)]:.1f}", f"{wk[(mn,'k24',f,'2024')]:.1f}"] for mn in ("S", "SW") for f in fs.index],
                   ["Supply", "Factory", "Added by daily variation, mean", "Standard error", "5th to 95th percentile", "Without August, mean of 5", "Increase with weekly pattern only"])
    # weather years 2017-2025
    sp = pd.read_csv(R / "history_spells.csv"); hr = pd.read_csv(R / "history_rule.csv")
    hv = sp[sp.mix == "half"].set_index("year").min7.sort_values(); n["hHalfWorst"] = f"{hv.index[0]} and {hv.index[1]}"
    wv = sp[sp.mix == "wind"].set_index("year").min7.sort_values(); n["hWindRank24"] = str(list(wv.index).index(2024) + 1)
    j = hr[(hr.alpha == .98) & (hr.load == "flat")]; old = j.year <= 2022
    n["hjSWbelow"] = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "all"}[int((j[old & j.wind].score < .98).sum())]
    n |= {"hjSW": rng(100 * j[old & j.wind].score, 1), "hjS": rng(100 * j[old & ~j.wind].score, 1), "hjSWin": rng(100 * j[~old & j.wind].score, 1)}
    pv = sp.pivot_table(index="year", columns="mix", values=["min7", "min14"]); jj = j.pivot_table(index="year", columns="wind", values="score")
    t["history"] = md([[y] + [f"{pv.loc[y,(k,x)]:.2f}" for k in ("min7", "min14") for x in ("solar", "wind", "half")] + [f"{100*jj.loc[y,False]:.1f}", f"{100*jj.loc[y,True]:.1f}"] for y in pv.index],
                      ["Year", "Solar, 7 days", "Wind, 7 days", "Half each, 7 days", "Solar, 14 days", "Wind, 14 days", "Half each, 14 days", "98% design, solar (%)", "98% design, solar and wind (%)"])
    n["mxgapSW"] = rng(f98 - rx["SW"])
    v = sp[sp.mix == "solar"].set_index("year").min7; n |= {"w23": f"{100*v[2023]:.0f}", "w24": f"{100*v[2024]:.0f}", "w25": f"{100*v[2025]:.0f}", "w25rank": int((v > v[2025]).sum() + 1)}
    # version 4: joint 80% designs in the weather years 2017-2022
    j8 = hr[(hr.alpha == .8) & (hr.load == "flat")]; o8 = j8.year <= 2022
    n |= {"hj80SW": rng(100 * j8[o8 & j8.wind].score, 1), "hj80S": rng(100 * j8[o8 & ~j8.wind].score, 1), "hj80SWin": rng(100 * j8[~o8 & j8.wind].score, 1),
          "hj80SWbelow": int((j8[o8 & j8.wind].score < .8 - 1e-9).sum()), "hj80Sbelow": int((j8[o8 & ~j8.wind].score < .8 - 1e-9).sum())}
    # version 5: storage of the joint 80% designs, and scores averaged over three-year windows of 2017-2022 (equal annual demand)
    jd = d[(d.tag == "main") & (d.load == "flat") & (d.alpha == .8) & (d.years == J)].set_index("menu"); n |= {"jE80S": f"{jd.E['S']:.0f}", "jE80SW": f"{abs(jd.E['SW']):.0f}"}
    for w_, k_ in ((True, "SW"), (False, "S")):
        sc_ = j8[o8 & (j8.wind == w_)].set_index("year").score.sort_index(); ma = sc_.rolling(3).mean().dropna()
        n |= {f"hj80{k_}ma": int((ma < .8 - 1e-9).sum()), f"hj80{k_}maN": len(ma), f"hj80{k_}maR": rng(100 * ma, 1)}
    # version 6: the same windows for the joint 90% and 98% designs
    for a_, ka in ((.9, "90"), (.98, "98")):
        for w_, k_ in ((True, "SW"), (False, "S")):
            sc_ = hr[(hr.alpha == a_) & (hr.load == "flat") & (hr.year <= 2022) & (hr.wind == w_)].set_index("year").score.sort_index(); ma = sc_.rolling(3).mean().dropna()
            n |= {f"hj{ka}{k_}below": int((sc_ < a_ - 1e-9).sum()), f"hj{ka}{k_}ma": int((ma < a_ - 1e-9).sum()), f"hj{ka}{k_}maR": rng(100 * ma, 1), f"hj{ka}{k_}maR2": rng(100 * ma, 2)}
    # version 4: target designs re-dispatched under the hourly rule (revision.py, tags r4_*)
    r4 = rv[rv.tag.str.startswith("r4_")].copy(); assert (r4.status_rule == "Optimal").all()
    r4["settle"] = p_.loc[r4.index].map(lambda q: q.get("settle", "smp")); r4["wcap"] = p_.loc[r4.index].map(lambda q: q.get("wcap", np.nan)); r4["dev"] = r4.cost_rule - r4.cost
    n |= {"rdmain": f"{r4[r4.tag == 'r4_main'].dev.max():.2f}", "rdrec": f"{r4[r4.tag == 'r4_rec'].dev.max():.2f}", "rdmax": f"{r4.dev.max():.2f}", "rdmin": f"{r4.dev.min():.4f}",
          "rdviol": f"{r4.viol_rule.max():.1e}", "rdgap": f"{r4.gap_rule.max():.1e}",
          "rdmain98": f"{r4[(r4.tag == 'r4_main') & (r4.alpha == .98)].dev.max():.2f}", "rdrec98": f"{r4[(r4.tag == 'r4_rec') & (r4.alpha == .98)].dev.max():.2f}"}
    # REC case: contracts at 98% and wind limits (cost of the LP design; the re-dispatch above bounds the rule effect)
    st = lambda mn, a: d[(d.tag == "settle") & (d.settle == "smprec") & (d.menu == mn) & (d.alpha == a)].set_index("years").reindex(list(Y))
    s98_ = st("SW", .98); a0r = st("SW", 0.0).cost; a0m = cost("SW", "flat", 0.0)
    assert d[(d.tag == "settle") & (d.settle == "smprec") & (d.alpha == 0.0)].rule.all()
    n |= {"recXw98": rng(s98_.Xw), "recXs98": rng(s98_.Xs), "recEx98": rng(100 * s98_.excess), "recE98": rng(s98_.E), "recA0": rng(a0r, 1), "recA0m": rng(a0m, 1)}
    def wc(stl, cap, a):
        z = r4[(r4.tag == "r4_wc") & (r4.settle == stl) & (r4.wcap == cap) & (r4.alpha == a)].set_index("years").cost.reindex(list(Y)); assert z.notna().all(); return z
    full = {("smp", .8): cost("SW", "flat", .8), ("smp", .98): cost("SW", "flat", .98), ("smprec", .8): st("SW", .8).cost, ("smprec", .98): s98_.cost}
    rows = []
    for cap in (10.0, 20.0, 40.0, None):
        g = (lambda s_, a: full[(s_, a)]) if cap is None else (lambda s_, a, c=cap: wc(s_, c, a))
        rows.append(["None" if cap is None else f"{cap:.0f} MW"] + [rng(g(s_, a)) for s_ in ("smp", "smprec") for a in (.8, .98)] + [f"{pc(g('smp', .98), a0m).mean():.0f}", f"{pc(g('smprec', .98), a0r).mean():.0f}"])
        if cap is not None:
            k_ = f"{cap:.0f}"; n |= {f"wcR98_{k_}": rng(wc("smprec", cap, .98)), f"wcM98_{k_}": rng(wc("smp", cap, .98)), f"pwcR98_{k_}": f"{pc(wc('smprec', cap, .98), a0r).mean():.0f}",
                                     f"pwcM98_{k_}": f"{pc(wc('smp', cap, .98), a0m).mean():.0f}", f"wcR80_{k_}": rng(wc("smprec", cap, .8)), f"wcM80_{k_}": rng(wc("smp", cap, .8))}
    for cap in (10.0, 20.0, 40.0, None):                    # version 5: REC credit against the main case at the same wind limit
        k_ = "None" if cap is None else f"{cap:.0f}"; dm_ = full[("smp", .98)] - full[("smprec", .98)] if cap is None else wc("smp", cap, .98) - wc("smprec", cap, .98)
        n |= {f"sav{k_}": f"{dm_.mean():.0f}", f"savR{k_}": rng(dm_)}
    t["recwc"] = md(rows, ["Wind limit", "SMP (main): 80%", "SMP (main): 98%", "SMP plus REC: 80%", "SMP plus REC: 98%", "Premium at 98%, SMP (%)", "Premium at 98%, SMP plus REC (%)"])
    # corporate RECs needed by the REC-priced annual claim, and higher REC prices
    hh = pd.read_csv(pathlib.Path(I) / "hourly_2023_2025.csv.gz", index_col=0, parse_dates=True); hh = hh[~((hh.index.month == 2) & (hh.index.day == 29))]
    recp = experiments.prices("2025")["rec"]; ri = d[(d.tag == "instr") & (d.instr == "rec") & (d.menu == "SW") & (d.load == "flat")].set_index("years").reindex(list(Y)); assert ri.rule.all()
    gwh = np.array([ri.c_instr[y] * hh.loc[str(y), "load_flat"].sum() / recp / 1000 for y in Y])
    n |= {"recGWh": rng(gwh), "recGWhPct": rng(100 * gwh / 110.0)}       # 0.11 TWh traded on the corporate REC platform in 2025 (Korea Energy Agency, 2026)
    base_inc = d[(d.tag == "instr_t") & (d.menu == "SW") & (d.alpha == .98)].set_index("years").cost.reindex(list(Y)) - ri.cost
    for rx_, nm in ((1.2, "20"), (1.5, "50")):
        qq = d[(d.tag == "instr_rp") & (d.popt.map(lambda s: json.loads(s).get("rec")) == round(rx_ * recp, 3))]
        a0_ = qq[qq.alpha == 0.0].set_index("years").cost.reindex(list(Y)); a98_ = qq[qq.alpha == .98].set_index("years").cost.reindex(list(Y)); assert a0_.notna().all() and a98_.notna().all()
        assert qq[qq.alpha == 0.0].rule.all()
        n |= {f"rp{nm}a0": rng(a0_), f"rp{nm}a98": rng(a98_), f"rp{nm}inc": rng(a98_ - a0_), f"rp{nm}pct": f"{pc(a98_, a0_).mean():.0f}"}
    n["incRecBase"] = rng(base_inc)
    # 80% without the nuclear credit: contracts and storage
    nc = d[(d.tag == "recog") & (d.f == "none") & (d.menu == "SW") & (d.alpha == .8)].set_index("years").reindex(list(Y))
    n |= {"nc80E": rng(nc.E), "nc80Xw": rng(nc.Xw), "nc80Xs": rng(nc.Xs)}


if __name__ == "__main__":
    n, t = main(*sys.argv[1:5]); print(json.dumps(n, ensure_ascii=False, indent=1))
