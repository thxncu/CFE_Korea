"""Saturday and Sunday-holiday use relative to working days, from ten Korean factories (Lee et al., 2022).

usage: python factory_weeks.py <figshare archive 14822256.zip> <output folder>
The archive (figshare 10.6084/m9.figshare.14822256, CC BY 4.0) is read in memory; nothing is extracted.
Writes factory_daytype_ratios.csv (factory, daytype, hour, ratio), factory_daily_factors.csv (working-day use relative
to the mean working day of the same month, in date order) and factory_summary.csv.
"""
import io, pathlib, sys, zipfile
import numpy as np, pandas as pd

FAC = ["Cement_1", "Cement_2", "Forge_1", "Forge_2", "Metal_1", "Metal_2", "Metal_3", "Paper", "Steel_1", "Steel_2"]
# statutory holidays, March-September 2019 (5 May and 12 May fell on Sundays; 6 May was a substitute holiday)
HOL = pd.to_datetime(["2019-03-01", "2019-05-05", "2019-05-06", "2019-05-12", "2019-06-06", "2019-08-15", "2019-09-12", "2019-09-13", "2019-09-14"])
# Labour Day (not a statutory holiday) and the two demand-response event days are left out
SKIP = pd.to_datetime(["2019-05-01", "2019-05-15", "2019-06-13"])


def series(path):
    outer = zipfile.ZipFile(path); inner = zipfile.ZipFile(io.BytesIO(outer.read("Data_list.zip"))); S = {}
    for f in FAC:
        d = pd.read_csv(io.BytesIO(inner.read(f"Data_list/Factories/{f}.csv"))); d.columns = ["t", "kw"]
        S[f] = d.set_index(pd.to_datetime(d.t, format="%Y-%m-%d %H:%M")).kw
    idx = pd.date_range("2019-03-01", "2019-09-30 23:59", freq="min")
    return pd.DataFrame({f: S[f].reindex(idx) for f in FAC})


def main(src, out):
    M = series(src)
    q1, q3 = M.quantile(.25), M.quantile(.75); M = M.mask(M > q3 + 1.5 * (q3 - q1))       # the authors' outlier rule
    n = M.notna().resample("h").sum(); H = M.resample("h").mean().where(n >= 45)        # hourly mean from at least 45 minutes
    day = H.index.normalize(); H = H.where(H.notna().groupby(day).transform("sum") >= 22)  # days with at least 22 valid hours
    dt = pd.Series(np.where(day.isin(HOL) | (H.index.dayofweek == 6), "hol", np.where(H.index.dayofweek == 5, "sat", "work")), index=H.index).where(~day.isin(SKIP))
    prof = H.groupby([dt, H.index.hour]).mean()
    r = pd.concat({k: prof.loc[k] / prof.loc["work"] for k in ("sat", "hol")}, names=["daytype", "hour"]).stack().rename("ratio")
    r = r.reorder_levels([2, 0, 1]).rename_axis(["factory", "daytype", "hour"]).sort_index(); assert r.notna().all() and len(r) == len(FAC) * 48
    E = H.groupby(day).mean(); t = dt.groupby(day).first(); w = E[t == "work"]; nt = [22, 23] + list(range(8))
    m = E.index.month; wm = {f: w[f].groupby(w.index.month).transform("mean") for f in FAC}
    byM = {k: pd.DataFrame({f: E[f][t == k].groupby(m[t == k]).mean() / w[f].groupby(w.index.month).mean() for f in FAC}) for k in ("sat", "hol")}
    fct = pd.concat({f: (w[f] / wm[f] - 1).dropna() for f in FAC}, names=["factory", "date"]).rename("factor")
    s = pd.DataFrame({"days_work": w.notna().sum(), "days_sat": E[t == "sat"].notna().sum(), "days_hol": E[t == "hol"].notna().sum(),
                      "sat_over_work": E[t == "sat"].mean() / w.mean(), "hol_over_work": E[t == "hol"].mean() / w.mean(),
                      "night_share_work": prof.loc["work"].loc[nt].sum() / prof.loc["work"].sum(), "cv_daily_work": w.std() / w.mean(), "mean_kw_work": w.mean(),
                      "cv_within_month": pd.Series({f: (w[f] / wm[f] - 1).std() for f in FAC}), "lag1_within_month": pd.Series({f: (w[f] / wm[f] - 1).dropna().autocorr(1) for f in FAC}),
                      "sat_month_min": byM["sat"].min(), "sat_month_max": byM["sat"].max(), "hol_month_min": byM["hol"].min(), "hol_month_max": byM["hol"].max()})
    out = pathlib.Path(out); r.to_csv(out / "factory_daytype_ratios.csv"); fct.to_csv(out / "factory_daily_factors.csv", float_format="%.6g"); s.rename_axis("factory").to_csv(out / "factory_summary.csv", float_format="%.6g")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
