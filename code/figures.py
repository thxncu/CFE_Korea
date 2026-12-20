"""Figures 1-6 of the manuscript, drawn from the CSV tables of summarise.py.

usage: python figures.py <tables folder> <results folder> <inputs folder> <output folder>
"""
import pathlib, sys
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt

Y = ["2023", "2024", "2025"]
SOL, MIX, GRY, DRK = "#C46A00", "#1F5F99", "#8A8A8A", "#222222"
LC = {"flat": ("Flat", DRK, "o", "-"), "k24": ("Primary metals", MIX, "s", "--"), "k26": ("Electronics", "#2E7D5B", "D", "-."), "k30": ("Motor vehicles", "#B07AA1", "^", (0, (5, 1, 1, 1, 1, 1))), "k25": ("Metal products", SOL, "v", (0, (2, 1)))}
YC = {"2023": ("#6BAED6", "-"), "2024": ("#2E7D5B", "--"), "2025": ("#B07AA1", "-.")}


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.linewidth": .8})


def letter(ax, s, dx=-.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def fig1(h, eq):
    """Average day of a solar contract as generated and as recorded; matched share by rule, load and technology."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=.68))
    z = h[h.index.year == 2025]; g = z.sol_jeonnam * z.load_flat.sum() / z.sol_jeonnam.sum(); m = g.groupby(g.index.month).transform("mean")
    x = np.arange(24); ph = g.groupby(g.index.hour).mean(); mo = m.groupby(m.index.hour).mean()
    a.fill_between(x, 0, ph, color=SOL, alpha=.22, lw=0); a.plot(x, ph, color=SOL, lw=1.8); a.plot(x, mo, color=MIX, lw=1.8, ls="--"); a.axhline(10, color=DRK, lw=1, ls=":")
    a.set(xlabel="Hour of day", ylabel="Average power (MW)", xlim=(0, 23), ylim=(0, 36), xticks=[0, 6, 12, 18, 23]); a.set_title("Flat 10 MW load, solar contract")
    a.text(15.1, 30, "Generated", color="#8F4D00", fontsize=8); a.text(.3, 11, "Recorded,\nmonthly\naverage", color=MIX, fontsize=8, va="bottom")
    a.annotate("Load", (21, 10), (20.2, 5.4), fontsize=8, color=DRK, arrowprops=dict(arrowstyle="-", lw=.6))
    r = eq[eq.Q == 1]; rows = []
    for ld in ("flat", "k24", "k26", "k30", "k25"):
        for mx in ("solar", "wind"):
            rows.append((ld, mx, f"{LC[ld][0]}, {mx}"))
    for i, (ld, mx, nm) in enumerate(rows):
        q = r[(r.load == ld) & (r.mix == mx)]; yy = -i - .6 * (i // 2)
        hy, mt, an = (100 * q[k] for k in ("hourly", "monthly", "annual"))
        b.plot([hy.mean(), mt.mean()], [yy, yy], color="#C9C9C9", lw=1.4, zorder=1)
        b.plot([hy.min(), hy.max()], [yy, yy], color=SOL, lw=3, solid_capstyle="round", zorder=2); b.plot(hy.mean(), yy, "o", color=SOL, ms=6, zorder=3, label="Hourly supply" if i == 0 else None)
        b.plot(mt.mean(), yy, "D", mfc="white", mec=MIX, mew=1.4, ms=5.4, zorder=4, label="Monthly averaging" if i == 0 else None)
        b.plot(an.mean(), yy, "|", color=DRK, ms=10, mew=1.6, zorder=5, label="Annual averaging" if i == 0 else None)
    b.set_yticks([-i - .6 * (i // 2) for i in range(10)]); b.set_yticklabels([q[2] for q in rows]); b.set(xlim=(38, 103), ylim=(-12.1, .7), xlabel="Demand recorded as supplied (%)")
    b.legend(loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=3, handletextpad=.2, columnspacing=.9, borderaxespad=.2)
    letter(a, "a"); letter(b, "b", dx=-.4); return fig


def fig2(c, p, gp, rec):
    """Cost against the hourly target by weather year and supply menu; cost components of the joint design."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.12], wspace=.36))
    for a, mn, nm in ((ax[0], "S", "Solar and storage"), (ax[1], "SW", "Solar, wind and storage")):
        q = c[(c.menu == mn) & (c.load == "flat") & (c.alpha >= .5)]
        for y in Y:
            a.plot(100 * q.alpha, q[y], color=YC[y][0], ls=YC[y][1], lw=1.6, label=y, zorder=3)
        a.plot(100 * q.alpha, q.joint, color=DRK, lw=.9, marker="o", ms=3.2, label="Joint design", zorder=2)
        a.axhline(gp, color="#555555", lw=.9, ls=":"); a.axhline(rec, color="#555555", lw=.9, ls=":")
        a.set(xlabel="Hourly target (%)", ylim=(130, 620), xlim=(48, 101.5), xticks=[50, 60, 70, 80, 90, 100]); a.set_title(nm)
    ax[0].set_ylabel("Average cost (KRW/kWh)"); ax[1].tick_params(labelleft=False); ax[0].legend(loc="upper left", handlelength=2.2, labelspacing=.3)
    ax[1].text(50, gp - 6, "Annual claim, Green Premium", fontsize=8, va="top", color="#444444"); ax[1].text(50, rec + 6, "Annual claim, RECs", fontsize=8, va="bottom", color="#444444")
    a = ax[2]; q = p[(p.load == "flat") & (p.years == "2023+2024+2025")].set_index(["menu", "alpha"])
    P = [("PPA energy, net of resale", lambda r: r.c_ppa + r.c_credit, "#E9B872", ""), ("Network and balancing", lambda r: r.c_add + r.c_net, "#8C6BB1", "//"), ("Storage", lambda r: r.c_ess, "#3A7D44", ""),
         ("Retail supply", lambda r: r.c_grid, "#9DB4C8", ".."), ("Annual claims", lambda r: r.c_instr, "#333333", "")]
    X = [0, 1.35, 2.15, 3.5, 4.3]; K = [("S", 0.0), ("S", .9), ("SW", .9), ("S", .98), ("SW", .98)]
    for x, k in zip(X, K):
        if k not in q.index: continue
        r = q.loc[k]; base = 0
        for nm, f, col, ht in P:
            v = float(f(r)); a.bar(x, v, .68, bottom=base, color=col, hatch=ht, edgecolor="white", lw=.4, label=nm if x == 0 else None); base += v
        a.text(x, base + 6, f"{base:.0f}", ha="center", fontsize=8)
    a.set_xticks(X); a.set_xticklabels(["S", "S", "SW", "S", "SW"]); a.set_title("Cost components, joint design"); a.set_ylim(0, 620); a.set_xlim(-.6, 4.9)
    for x, s in ((0, "Annual\nclaim"), (1.75, "90%"), (3.9, "98%")):
        a.text(x, -.105, s, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    hd, lb = a.get_legend_handles_labels(); a.legend(hd[::-1], lb[::-1], loc="upper left", labelspacing=.28, handlelength=1.3)
    for a, s in zip(ax, "abc"):
        letter(a, s, dx=-.1 if s != "a" else -.22)
    return fig


def figload(h, at):
    """Mean daily load by industry; increase in cost from the annual claim to a 98% score against night use, all industries."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.2], wspace=.28)); x = np.arange(24) + .5
    for k, (nm, col, mk, ls) in LC.items():
        a.plot(x, h["load_" + k].groupby(h.index.hour).mean(), color=col, ls=ls, lw=1.7 if k != "flat" else 1.1, label=nm)
    a.set(xlabel="Hour of day", ylabel="Mean load (MW)", xlim=(0, 24), ylim=(5, 18.4), xticks=[0, 6, 12, 18, 24]); a.set_title("Average day, 10 MW mean load"); a.legend(loc="upper left", ncol=2, labelspacing=.25, columnspacing=.9, handlelength=2.3, fontsize=7.5)
    for mn, nm, col, mk in (("S", "Solar and storage", SOL, "o"), ("SW", "Solar, wind and storage", MIX, "D")):
        z = at[at.load != "flat"]; big = z.load.isin(list(LC)); f = at[at.load == "flat"].iloc[0]
        b.vlines(100 * z.night, z[f"inc_{mn}_lo"], z[f"inc_{mn}_hi"], color=col, lw=.8, alpha=.45, zorder=1)
        b.plot(100 * z.night[~big], z[f"inc_{mn}"][~big], mk, color=col, mfc="white", mew=1.1, ms=4.6, zorder=3)
        b.plot(100 * z.night[big], z[f"inc_{mn}"][big], mk, color=col, ms=5.6, zorder=4); b.plot(100 * f.night, f[f"inc_{mn}"], "*", color=DRK, ms=9, zorder=5)
    b.set(xlabel="Use between 22:00 and 08:00 (% of demand)", ylabel="Increase from annual claim\nto 98% score (KRW/kWh)", xlim=(16.5, 45.5), ylim=(38, 218)); b.set_title("25 industries, 98% target")
    b.text(17.2, 182, "Solar and storage", color="#8F4D00", fontsize=8); b.text(17.2, 86, "Solar, wind and storage", color=MIX, fontsize=8)
    g = at.set_index("load"); lk = dict(arrowstyle="-", lw=.6, color="#666666", shrinkA=0, shrinkB=3)
    for k, nm, xy, ha in (("k14", "Wearing apparel", (17.2, 47), "left"), ("k25", "Metal products", (27.2, 57), "center"), ("k30", "Motor vehicles", (32.7, 44), "center"), ("k26", "Electronics", (38.0, 61), "center"), ("k24", "Primary metals", (45.3, 46), "right"), ("flat", "Flat load", (37.6, 127), "center")):
        b.annotate(nm, (100 * g.night[k], g.inc_SW[k]), xy, fontsize=8, color="#333333", ha=ha, va="center", arrowprops=lk)
    letter(a, "a", dx=-.16); letter(b, "b", dx=-.16); return fig


def fig3(sp, hr):
    """Deepest seven-day shortfall of solar, wind and a half-and-half mix by year; joint 98% designs operated by the rule in 2017-2025."""
    # Shows: Shortfalls and weather years: (a) lowest 7-day output by year for South Jeolla solar, mainland wind and a half-and-half mix; (b) hourly score of the joint 98% designs (flat load, solar or solar and wind) operated by the storage rule in each year 2017-2025.
    # Methods:
    # 1. Hourly KPX output since 2017, divided by its centred 365-day mean output to remove fleet growth.
    # 2. (a) Lowest seven-day mean of daily output in each year, as a share of that trend.
    # 3. (b) Capacities of the joint 2023-2025 designs for a 98% target, operated without foresight (store any excess, discharge on any deficit).
    # 4. (b) Loads take the 2024 month-hour profile and grid credit the 2023-2025 month-hour mean nuclear fraction; profiles are rescaled to the 2023-2025 mean capacity factors.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=.34))
    for mx, nm, mk, col, f in (("solar", "Solar, South Jeolla", "o", SOL, SOL), ("wind", "Wind, mainland", "s", MIX, MIX), ("half", "Half each", "D", DRK, "white")):
        z = sp[sp.mix == mx].sort_values("year"); a.plot(z.year, 100 * z.min7, mk, color=col, mfc=f, ms=5.5, mew=1.2, label=nm)
    a.axvspan(2022.5, 2025.5, color="#EDEDED", zorder=0); a.text(2024, 92, "Cost analysis", ha="center", fontsize=8, color="#444444", va="top")
    a.set(ylim=(0, 95), xlim=(2016.4, 2025.6), ylabel="Lowest 7-day output\n(% of trend)", xticks=range(2017, 2026, 2)); a.set_title("Worst week of output"); a.legend(loc="upper left", handletextpad=.2, labelspacing=.2, borderaxespad=.2)
    j = hr[(hr.alpha == .98) & (hr.load == "flat")]
    for w, nm, mk, col, ls in ((False, "Solar and storage", "o", SOL, "-"), (True, "Solar, wind and storage", "s", MIX, "--")):
        z = j[j.wind == w].sort_values("year"); b.plot(z.year, 100 * z.score, ls, marker=mk, color=col, ms=5, lw=1.1, label=nm)
    b.axvspan(2022.5, 2025.5, color="#EDEDED", zorder=0); b.axhline(98, color=DRK, lw=.9, ls=":")
    b.set(ylim=(96, 100), xlim=(2016.4, 2025.6), ylabel="Hourly score (%)", xlabel="Weather year", xticks=range(2017, 2026, 2)); b.set_title("Joint 98% designs in each weather year")
    b.legend(loc="lower right", handletextpad=.3, labelspacing=.25); letter(a, "a", dx=-.2); letter(b, "b"); return fig


def fig4(rows, w):
    """Cost of the 98% target under alternative rules, prices and technologies; cost against the limit on wind."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.32)); y = 0; tk, tl = [], []
    base = {m: rows[(rows.name == "Main case") & (rows.menu == m)].iloc[0] for m in ("S", "SW")}
    for g, sub in rows.groupby("group", sort=False):
        a.text(0, y, g, transform=a.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center", ha="right") if g != "Main" else None
        if g != "Main": a.texts[-1].set_x(-.02); y -= 1
        for nm, r in sub.groupby("name", sort=False):
            for m, col, mk, dy in (("S", SOL, "o", .14), ("SW", MIX, "D", -.14)):
                v = r[r.menu == m]
                if len(v):
                    v = v.iloc[0]; a.plot([v.lo, v.hi], [y + dy] * 2, color=col, lw=1.6, alpha=.75); a.plot(v.mean_, y + dy, mk, color=col, ms=4.6, label={"S": "Solar and storage", "SW": "Solar, wind and storage"}[m] if nm == "Main case" else None)
            tk.append(y); tl.append(nm); y -= 1
        y -= .25
    for m, col in (("S", SOL), ("SW", MIX)):
        a.axvline(base[m].mean_, color=col, lw=.8, ls=":", zorder=0)
    a.set_yticks(tk); a.set_yticklabels(tl); a.tick_params(axis="y", length=0); a.set(ylim=(y + .4, .8), xlabel="Cost at the 98% target (KRW/kWh)"); a.legend(loc="upper left", bbox_to_anchor=(-.05, 1.11), ncol=2, handletextpad=.2, columnspacing=1.0)
    sc = {.9: ("90%", "#7FB2D9", "s"), .98: ("98%", MIX, "D"), 1.0: ("100%", "#0B2E4F", "o")}
    for al, (nm, col, mk) in sc.items():
        z = w[np.isclose(w.alpha, al)].sort_values("wcap"); m = z[Y].mean(axis=1)
        b.fill_between(z.wcap, z[Y].min(axis=1), z[Y].max(axis=1), color=col, alpha=.18, lw=0); b.plot(z.wcap, m, color=col, marker=mk, ms=4, lw=1.6)
        b.text(z.wcap.max() + .7, m.iloc[-1], nm, color=col if al > .9 else "#3F78A6", fontsize=8, va="center")
    b.set(xlabel="Largest wind contract (MW)", ylabel="Average cost (KRW/kWh)", xlim=(-.8, 37)); b.set_title("Cost and access to wind"); letter(a, "a", dx=-.5, dy=1.03); letter(b, "b", dx=-.2, dy=1.03); return fig


def fig5(g):
    """Hourly score and PPA volume that follow from the price of the annual claim, without an hourly target."""
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(wspace=.32))
    for ld, (nm, col, mk, ls) in LC.items():
        z = g[g.load == ld].groupby("claim_price")
        for a, k in ((ax[0], "sc"), (ax[1], "used")):
            m, lo, hi = (100 * getattr(z[k], f)() for f in ("mean", "min", "max"))
            if ld == "flat": a.fill_between(m.index, lo, hi, color=col, alpha=.13, lw=0)
            a.plot(m.index, m, color=col, marker=mk, ls=ls, ms=3.6, lw=1.5, label=nm)
    for a in ax:
        for x, s, ha in ((10.322, "Green\nPremium", "left"), (76.301, "RECs", "right")):
            a.axvline(x, color="#777777", lw=.8, ls=":"); a.text(x + (1 if ha == "left" else -1), 2, s, fontsize=8, color="#444444", ha=ha, va="bottom")
        a.set(xlabel="Price of the annual claim (KRW/kWh)", ylim=(0, 100), xlim=(5, 80))
    ax[0].set_ylabel("Hourly score (%)"); ax[1].set_ylabel("Demand met by PPAs (%)"); ax[1].legend(loc="upper left", labelspacing=.25, handlelength=2.6); letter(ax[0], "a", dx=-.16); letter(ax[1], "b", dx=-.16); return fig


def lever_rows(d):
    """Range over weather years of the 98% cost for each rule or parameter variant."""
    q = d[(d.alpha == .98) & (d.load == "flat") & d.years.isin(Y)]
    V = [("Main", "Main case", q.tag == "main"),
         ("Accounting and settlement rules", "No grid credit", (q.tag == "recog") & (q.f == "none")), ("Accounting and settlement rules", "All carbon-free grid supply", (q.tag == "recog") & (q.f == "all")),
         ("Accounting and settlement rules", "No credit for excess", (q.tag == "settle") & (q.settle == "none")), ("Accounting and settlement rules", "Excess credited SMP plus REC", (q.tag == "settle") & (q.settle == "smprec")),
         ("Accounting and settlement rules", "No charge on excess capacity", q.tag == "net_off"),
         ("Prices and technology", "Solar price −20%", q.tag == "sol-20"), ("Prices and technology", "Solar price +20%", q.tag == "sol+20"), ("Prices and technology", "Wind price −20%", q.tag == "win-20"),
         ("Prices and technology", "Wind price +20%", q.tag == "win+20"), ("Prices and technology", "Low storage cost", q.tag == "ess_low"), ("Prices and technology", "High storage cost", q.tag == "ess_high"),
         ("Prices and technology", "Efficiency 75%", q.tag == "eta75"), ("Prices and technology", "Discount rate 7%", q.tag == "rate7")]
    out = []
    for g, n, s in V:
        for m, r in q[s].groupby("menu"):
            out.append(dict(group=g, name=n, menu=m, lo=r.cost.min(), hi=r.cost.max(), mean_=r.cost.mean(), n=len(r)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    matplotlib.use("Agg"); import summarise
    T, R, I, O = map(pathlib.Path, sys.argv[1:5]); O.mkdir(parents=True, exist_ok=True); style()
    h = pd.read_csv(I / "hourly_2023_2025.csv.gz", index_col=0, parse_dates=True); d = summarise.load(R); t = lambda n: pd.read_csv(T / f"{n}.csv"); ins = t("instruments")
    c = t("cost_main"); gp = float(c[(c.menu == "SW") & (c.load == "flat") & (c.alpha == 0)][Y].mean(axis=1).iloc[0]); rec = float(ins[(ins.menu == "SW") & (ins.instr == "rec") & (ins.load == "flat")][["cost_" + y for y in Y]].mean(axis=1).iloc[0])
    for k, f in {"Figure_1": fig1(h, pd.read_csv(R / "equalised.csv")), "Figure_2": fig2(c, t("portfolio_main"), gp, rec), "Figure_3": figload(h, t("industries")), "Figure_4": fig3(pd.read_csv(R / "history_spells.csv"), pd.read_csv(R / "history_rule.csv")), "Figure_5": fig4(lever_rows(d), t("windcap")), "Figure_6": fig5(t("claim_price"))}.items():
        f.savefig(O / f"{k}.png"); plt.close(f)
