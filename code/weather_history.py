"""Weather years 2017-2025: hourly Jeonnam solar and mainland wind shapes, low-output spells, and the joint 3-year designs
operated by the no-foresight rule in every year.

usage: python weather_history.py <folder holding the zip files> <hourly csv.gz> <results folder>
Capacity is not published by hour before 2023, so each series is divided by its centred 365-day mean output (a trend
that removes capacity growth) and rescaled to the 2023-2025 mean capacity factor of the model inputs.  Loads take the
2024 month-hour profile; the nuclear fraction takes its 2023-2025 month-hour mean.  Writes wind_regional_2017_2025.csv
beside the hourly file, and history_spells.csv and history_rule.csv to the results folder.
"""
import json, pathlib, sys
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_inputs as bi, model  # noqa: E402

NM = {"경기도": "gyeonggi", "강원도": "gangwon", "충청북도": "chungbuk", "충청남도": "chungnam", "전라북도": "jeonbuk", "전라남도": "jeonnam",
      "경상북도": "gyeongbuk", "경상남도": "gyeongnam", "제주도": "jeju", "제주": "jeju", "육지": "mainland"}


def regional(folder):
    a = bi.Archive(folder); b = "A3_지역별태양광풍력/A3_지역별태양광풍력_시간별_"; S = []
    for s in ("2017-01_to_2023-02", "2023-03_to_05", "2023-06_to_08", "2023-09_to_11"):
        d = a.csv(b + s + "_KPX.csv", low_memory=False); d.columns = ["d", "h", "reg", "solar", "wind"]
        S.append(d.melt(["d", "h", "reg"], var_name="src", value_name="mwh"))
    for s in ("2023-12", "2024", "2025"):
        d = a.csv(b + s + "_KPX.csv"); d.columns = ["d", "h", "reg", "src", "mwh"]
        d["src"] = d.src.str.strip().map({"태양광": "solar", "풍력": "wind"}); S.append(d)
    S = pd.concat(S); S["t"] = pd.to_datetime(S.d.astype(str)) + pd.to_timedelta(S.h.astype(int) - 1, unit="h"); S["mwh"] = bi.num(S.mwh)
    S["r"] = S.reg.str.strip().replace(NM); S.loc[~S.r.isin(NM.values()), "r"] = "metro"
    idx = pd.date_range("2017-01-01", "2025-12-31 23:00", freq="h")
    W = S[S.src == "wind"].groupby(["t", "r"]).mwh.sum().unstack().reindex(idx)
    sol = S[(S.src == "solar") & (S.r == "jeonnam")].groupby("t").mwh.sum().reindex(idx)
    reg = W.drop(columns=[c for c in W.columns if c in ("jeju", "mainland")]).sum(axis=1, min_count=1)   # provinces to November 2023
    both = int((reg.notna() & W["mainland"].notna()).sum()) if "mainland" in W else 0
    W["mainland"] = reg.combine_first(W["mainland"]) if "mainland" in W else reg                       # mainland total from December 2023
    W.attrs["overlap_hours"] = both
    return W, sol


def dark(idx):
    ly = np.where(idx.is_leap_year, 366, 365); g = 2 * np.pi / ly * (idx.dayofyear.values - 1)
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    de = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    la = np.radians(34.8); ha = np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(la) * np.cos(de)) - np.tan(la) * np.tan(de)))
    sr = (720 - 4 * (126.4 + ha) - eq) / 60 + 9; ss = (720 - 4 * (126.4 - ha) - eq) / 60 + 9; hr = idx.hour.values
    return (hr >= ss) | (hr + 1 <= sr)


def detrend(x):
    d = x.resample("D").sum(min_count=1); tr = d.rolling(365, center=True, min_periods=180).mean() / 24
    return x / tr.reindex(x.index, method="ffill").values


def main(folder, hourly, out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    Z = pd.read_csv(hourly, index_col=0, parse_dates=True); Z = Z[~((Z.index.month == 2) & (Z.index.day == 29))]
    W, sol = regional(folder)
    W.round(3).to_csv(pathlib.Path(hourly).with_name("wind_regional_2017_2025.csv"))
    sol = sol.where(~dark(sol.index), 0.0)
    keep = ~((W.index.month == 2) & (W.index.day == 29))
    ws = detrend(W.mainland)[keep]; ss = detrend(sol)[keep]
    ws = ws * Z.wind.mean() / ws.mean(); ss = ss * Z.sol_jeonnam.mean() / ss.mean()
    miss = {"wind": int(ws.isna().sum()), "solar": int(ss.isna().sum())}; ws = ws.fillna(ws.mean()); ss = ss.fillna(0.0)
    mh = Z.groupby([Z.index.month, Z.index.hour]).f_nuc.mean()
    L24 = Z[Z.index.year == 2024]; lp = {c: L24.groupby([L24.index.month, L24.index.hour])[c].mean() for c in Z.columns if c.startswith("load_")}
    R = [json.loads(q) for q in (pathlib.Path(out) / "results.jsonl").read_text().splitlines()]
    des = [r for r in R if r["tag"] == "main" and r["years"] == "2023+2024+2025" and r["alpha"] in (.8, .9, .98, 1.0) and r["status"] == "Optimal"]
    sp, ru = [], []
    for y in range(2017, 2026):
        w = ws[str(y)]; s = ss[str(y)]; ix = w.index; key = list(zip(ix.month, ix.hour))
        for mix, (a, b) in {"wind": (0, 1), "solar": (1, 0), "half": (.5, .5)}.items():
            g = (a * s / ss.mean() + b * w / ws.mean()).resample("D").mean()
            sp.append(dict(year=y, mix=mix, cf_rel=float(g.mean()), min7=float(g.rolling(7).mean().min()), min14=float(g.rolling(14).mean().min()),
                           min30=float(g.rolling(30).mean().min())))
        f = mh.reindex(key).values
        for r in des:
            ld = json.loads(r["dopt"])["load"]; t = dict(load=lp["load_" + ld].reindex(key).values, sol=s.values, win=w.values, f=f)
            ru.append(dict(year=y, load=ld, wind=json.loads(r["popt"])["wind"], alpha=r["alpha"], Xs=r["Xs"], Xw=r["Xw"], E=r["E"],
                           score=model.rule_dispatch(t, r["Xs"], r["Xw"], r["E"])))
    pd.DataFrame(sp).to_csv(out / "history_spells.csv", index=False); pd.DataFrame(ru).to_csv(out / "history_rule.csv", index=False)
    (out / "history_report.json").write_text(json.dumps({"missing_hours": miss, "overlap_hours": W.attrs.get("overlap_hours")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
