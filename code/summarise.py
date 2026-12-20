"""Turn results.jsonl into tables (CSV) and the numbers quoted in the text.

usage: python summarise.py <results folder> <inputs folder> <output folder>
"""
import json, pathlib, sys
import numpy as np, pandas as pd

Y = ("2023", "2024", "2025"); J = "2023+2024+2025"
IND = {"flat": ("--", "Flat (benchmark)"), "k10": ("10", "Food products"), "k11": ("11", "Beverages"), "k12": ("12", "Tobacco products"), "k13": ("13", "Textiles"), "k14": ("14", "Wearing apparel"),
       "k15": ("15", "Leather and footwear"), "k16": ("16", "Wood products"), "k17": ("17", "Pulp and paper"), "k18": ("18", "Printing"), "k19": ("19", "Coke and refined petroleum"), "k20": ("20", "Chemicals"),
       "k21": ("21", "Pharmaceuticals"), "k22": ("22", "Rubber and plastics"), "k23": ("23", "Non-metallic minerals"), "k24": ("24", "Primary metals"), "k25": ("25", "Fabricated metal products"),
       "k26": ("26", "Electronic components and computers"), "k27": ("27", "Medical and precision instruments"), "k28": ("28", "Electrical equipment"), "k29": ("29", "Other machinery"), "k30": ("30", "Motor vehicles"),
       "k31": ("31", "Other transport equipment"), "k32": ("32", "Furniture"), "k33": ("33", "Other manufacturing"), "k63": ("63", "Information services")}


def load(folder, rule=True):
    d = pd.DataFrame([json.loads(q) for q in (pathlib.Path(folder) / "results.jsonl").read_text().splitlines()])
    o = d.dopt.map(json.loads); p = d.popt.map(json.loads)
    d["load"] = o.map(lambda s: s.get("load", "flat")); d["f"] = o.map(lambda s: s.get("f", "nuc")); d["sol"] = o.map(lambda s: s.get("sol", "jeonnam"))
    d["we"] = o.map(lambda s: s.get("we", 1.0)); d["seed"] = o.map(lambda s: s.get("seed", 0)); d["menu"] = p.map(lambda s: "SW" if s.get("wind") else "S"); d["settle"] = p.map(lambda s: s.get("settle", "smp")); d["instr"] = p.map(lambda s: s.get("instr", "gp"))
    d["wcap"] = p.map(lambda s: s.get("wcap", np.nan))
    f = pathlib.Path(folder) / "rule0.csv"                 # annual-claim portfolios re-solved under the hourly supply rule
    d["rule"] = False
    if rule and f.exists():
        r = pd.read_csv(f); r = r[r.key.notna() & (r.key != "")].set_index("key"); k = d.key.isin(r.index) & (d.alpha == 0.0)
        for c in ("cost", "Xs", "Xw", "gen", "used", "excess", "grid", "c_ppa", "c_add", "c_grid", "c_credit", "c_instr", "c_net", "c_ess"):
            d.loc[k, c] = d.loc[k, "key"].map(r[c]).values
        d.loc[k, "score"] = d.loc[k, "key"].map(r.score.map(json.loads)).values; d.loc[k, "E"] = 0.0; d["rule"] = k
        miss = d[(d.alpha == 0.0) & (d.instr != "none") & ~k]
        if len(miss):                                   # every annual claim must be evaluated under the hourly rule
            raise RuntimeError(f"{len(miss)} annual-claim runs have no entry in rule0.csv (tags {sorted(set(miss.tag))}); run revision.py first")
        for c in ("dis", "chg", "Kg", "Kr", "curt", "B", "P", "recon", "peak_chg"):
            if c in d: d.loc[k, c] = np.nan
    d["sc"] = d.score.map(lambda s: min(s) if isinstance(s, list) else np.nan)
    return d


def redispatch(folder):
    """Version 4: LP designs re-dispatched with direct use fixed by the hourly rule (revision.py, tags r4_*)."""
    v = pd.DataFrame([json.loads(q) for q in (pathlib.Path(folder) / "revision.jsonl").read_text().splitlines()]); v = v[v.tag.str.startswith("r4_")].copy()
    p = v.popt.map(json.loads); v["menu"] = p.map(lambda s: "SW" if s.get("wind") else "S"); v["settle"] = p.map(lambda s: s.get("settle", "smp")); v["wcap"] = p.map(lambda s: s.get("wcap", np.nan))
    return v[["tag", "menu", "settle", "wcap", "alpha", "years", "cost", "cost_rule", "Xs", "Xw", "E", "E_rule", "excess", "excess_rule"]].sort_values(["tag", "menu", "settle", "wcap", "alpha", "years"])


def shortfall(daily):
    """Deepest n-day mean of daily solar output relative to its centred 365-day mean."""
    s = pd.read_csv(daily); s["t"] = pd.to_datetime(s.t); s = s.set_index("t").asfreq("D"); out = []
    for nm, x in {"South Jeolla": s.jeonnam, "Mainland": s.drop(columns="jeju").sum(axis=1, min_count=9)}.items():
        r = x / x.rolling(365, center=True, min_periods=180).mean()
        for n in (1, 3, 7, 14):
            q = r.rolling(n).mean()
            for y, v in q.groupby(q.index.year).min().items():
                out.append({"area": nm, "days": n, "year": int(y), "ratio": float(v), "end": str(q[q.index.year == y].idxmin().date())})
    return pd.DataFrame(out)


def atlas(d, hourly, eq):
    """One row per industry load: night use, cost of the annual claim and of 98%, and settlement shares (means over weather years)."""
    h = pd.read_csv(hourly, index_col=0, parse_dates=True); nt = (h.index.hour < 8) | (h.index.hour >= 22)
    q = d[d.tag.isin(["main", "atlas"]) & d.years.isin(Y)]; e = eq[(eq.Q == 1) & (eq.mix == "solar")].groupby("load"); out = []
    for k, (c, nm) in IND.items():
        r = dict(load=k, ksic=c, industry=nm, night=h.loc[nt, "load_" + k].sum() / h["load_" + k].sum(), peak=h["load_" + k].max())
        for mn in ("SW", "S"):
            w = q[(q.load == k) & (q.menu == mn)].pivot_table(index="alpha", columns="years", values="cost")
            r |= {f"a0_{mn}": w.loc[0.0].mean(), f"c98_{mn}": w.loc[.98].mean(), f"inc_{mn}": (w.loc[.98] - w.loc[0.0]).mean(), f"inc_{mn}_lo": (w.loc[.98] - w.loc[0.0]).min(), f"inc_{mn}_hi": (w.loc[.98] - w.loc[0.0]).max(),
                  f"pct_{mn}": 100 * (w.loc[.98] / w.loc[0.0] - 1).mean()}
            if mn == "SW": r["c90_SW"] = w.loc[.9].mean(); r["sc0"] = q[(q.load == k) & (q.menu == mn) & (q.alpha == 0)].sc.mean()
        r["eq_hourly"] = e.hourly.mean()[k]; r["eq_monthly"] = e.monthly.mean()[k]; out.append(r)
    return pd.DataFrame(out)


def tables(d):
    T = {}
    m = d[d.tag == "main"]
    c = m.pivot_table(index=["menu", "load", "alpha"], columns="years", values="cost"); c.columns = ["joint" if k == J else k for k in c.columns]
    T["cost_main"] = c.reset_index()
    keep = ["menu", "load", "alpha", "years", "cost", "Xs", "Xw", "E", "B", "gen", "used", "excess", "curt", "grid", "Kg", "c_ppa", "c_add", "c_grid", "c_credit", "c_instr", "c_net", "c_ess", "sc"]
    T["portfolio_main"] = m[keep].sort_values(keep[:4])
    o = m[m.alpha.isin([.8, .9, .95, .98, 1.0])]
    T["out_of_sample"] = o[["menu", "load", "alpha", "years"] + [f"oos_{k}_{y}" for k in ("pf", "rule") for y in Y]].sort_values(["menu", "load", "alpha", "years"])
    T["cost_actual_prices"] = d[d.tag == "actual"].pivot_table(index=["menu", "load", "alpha"], columns="years", values="cost").reset_index()
    T["recognition"] = d[d.tag == "recog"].pivot_table(index=["menu", "f", "alpha"], columns="years", values="cost").reset_index()
    T["settlement"] = d[d.tag == "settle"].pivot_table(index=["menu", "settle", "alpha"], columns="years", values="cost").reset_index()
    T["instruments"] = d[d.tag == "instr"].pivot_table(index=["menu", "instr", "load"], columns="years", values=["cost", "sc"]).pipe(lambda q: q.set_axis([f"{a}_{b}" for a, b in q.columns], axis=1)).reset_index()
    T["region"] = d[d.tag == "region"].pivot_table(index=["menu", "sol", "alpha"], columns="years", values="cost").reset_index()
    T["windcap"] = d[d.tag == "windcap"].pivot_table(index=["wcap", "alpha"], columns="years", values="cost").reset_index()
    T["instr_target"] = d[d.tag.isin(["instr_t", "instr_nc"])].pivot_table(index=["menu", "tag", "alpha"], columns="years", values=["cost", "sc"]).pipe(lambda q: q.set_axis([f"{a}_{b}" for a, b in q.columns], axis=1)).reset_index()
    T["capsplit"] = d[d.tag == "capsplit"].pivot_table(index=["settle", "alpha"], columns="years", values="cost").reset_index()
    T["instr_price"] = d[d.tag == "instr_rp"].assign(rec=lambda q: q.popt.map(lambda s: json.loads(s)["rec"])).pivot_table(index=["rec", "alpha"], columns="years", values="cost").reset_index()
    s = d[~d.tag.isin(["main", "actual", "recog", "settle", "instr", "instr_t", "instr_nc", "instr_rp", "capsplit", "region", "windcap", "gpprice", "atlas", "week", "daily"])]
    g = d[(d.tag == "gpprice") | ((d.tag == "main") & (d.alpha == 0) & (d.menu == "SW") & (d.years != J)) | ((d.tag == "instr") & (d.instr == "rec") & (d.menu == "SW"))].copy()
    g["claim_price"] = np.where(g.tag == "gpprice", g.popt.map(lambda q: json.loads(q).get("gp", np.nan)), np.where(g.tag == "main", 10.322, 76.301))
    T["claim_price"] = g[["load", "claim_price", "years", "cost", "sc", "Xs", "Xw", "used", "Kg", "Kr"]].sort_values(["load", "claim_price", "years"])
    T["week"] = d[d.tag == "week"].pivot_table(index=["menu", "load", "we", "alpha"], columns="years", values="cost").reset_index()
    T["daily"] = d[d.tag == "daily"].pivot_table(index=["menu", "load", "we", "seed", "alpha"], columns="years", values="cost").reset_index()
    T["sensitivity"] = s.pivot_table(index=["menu", "tag", "alpha"], columns="years", values="cost").reset_index()
    return T


if __name__ == "__main__":
    R, I, O = map(pathlib.Path, sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True)
    d = load(R); T = tables(d); T["rule_redispatch"] = redispatch(R); T["solar_shortfall"] = shortfall(I / "solar_daily_2017_2025.csv"); T["industries"] = atlas(d, I / "hourly_2023_2025.csv.gz", pd.read_csv(R / "equalised.csv"))
    for k, v in T.items():
        v.to_csv(O / f"{k}.csv", index=False, float_format="%.6g")
    print(len(d), "solutions;", {k: len(v) for k, v in T.items()})
    print("max violation %.2e, stationarity %.2e, gap %.2e, reconstruction %.2e" % (d.viol.max(), d.stat.max(), d.gap.max(), d.recon.abs().max()))
