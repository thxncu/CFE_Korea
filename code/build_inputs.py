"""Build the 2023-2025 hourly input panel directly from the two source archives.

usage: python build_inputs.py <folder holding the zip files> <KOSIS coefficient csv> <output csv.gz>
Archives are only read; nothing is extracted to disk.  The coefficient file holds KEPCO's
hourly electricity-use coefficients by two-digit industry (KOSIS table 310/DT_3664N_75):
mean use in an hour of the day, by month, relative to the month's mean hour (= 1000).
"""
import io, json, pathlib, sys, unicodedata, zipfile
import numpy as np, pandas as pd, openpyxl

HERE = pathlib.Path(__file__).resolve().parent
PAR = json.loads((HERE / "params.json").read_text(encoding="utf-8"))
IDX = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")


class Archive:
    def __init__(self, folder):
        self.files = {}
        for f in sorted(pathlib.Path(folder).glob("*.zip")):
            z = zipfile.ZipFile(f)
            for i in z.infolist():
                n = i.filename if i.flag_bits & 0x800 else i.filename.encode("cp437").decode("utf-8", "replace")
                n = unicodedata.normalize("NFC", n)
                if not n.startswith("__MACOSX") and not i.is_dir():
                    self.files[n] = (z, i)

    def read(self, name):
        z, i = self.files[name]
        return z.read(i)

    def csv(self, name, **kw):
        b = self.read(name)
        for enc in ("utf-8-sig", "cp949"):
            try:
                return pd.read_csv(io.StringIO(b.decode(enc)), **kw)
            except UnicodeDecodeError:
                pass
        raise ValueError(name)


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def industry_loads(path, mean=10.0):
    """Hourly load by industry: monthly 24-hour profile repeated on every day, scaled to the same annual mean (MW)."""
    k = pd.read_csv(path, dtype={"ksic": str}, encoding="utf-8-sig")
    assert not k.duplicated(["year", "month", "hour_ending", "ksic"]).any() and len(k) == k.ksic.nunique() * 3 * 12 * 24
    w = k.set_index(["year", "month", "hour_ending", "ksic"]).coefficient.unstack()
    L = w.loc[list(zip(IDX.year, IDX.month, IDX.hour + 1))].set_axis(IDX).astype(float)
    return (L * mean / L.groupby(IDX.year).transform("mean")).add_prefix("load_k")


def main(folder, coef, out):
    a = Archive(folder); rep = {}
    # system marginal price
    L = []
    for y in (2023, 2024, 2025):
        d = a.csv(f"A1_SMP/A1_육지SMP_시간별_{y}_EPSIS.csv")
        m = d.melt("기간", [f"{h:02d}시" for h in range(1, 25)])
        m.index = pd.to_datetime(m["기간"]) + pd.to_timedelta(m["variable"].str[:2].astype(int) - 1, unit="h")
        L.append(m["value"].astype(float))
    smp = pd.concat(L).sort_index(); assert smp.index.equals(IDX) and smp.notna().all()
    # generation by fuel
    b = "A2_연료원별거래량/A2_연료원별_시간별거래량_"
    f23 = a.csv(b + "2023_KPX.csv"); f25 = a.csv(b + "2025_KPX.csv")
    wb = openpyxl.load_workbook(io.BytesIO(a.read(b + "2024_KPX.xlsx")), read_only=True, data_only=True)
    r = list(wb.worksheets[0].iter_rows(values_only=True)); k = next(i for i, q in enumerate(r) if q[0] and "일자" in str(q[0]))
    f24 = pd.DataFrame(r[k + 1:]).dropna(subset=[0]).iloc[:, :5]
    G = []
    for d in (f23, f24, f25):
        d = d.copy(); d.columns = ["d", "h", "fuel", "cap", "mwh"]
        d["t"] = pd.to_datetime(d.d.astype(str).str.replace("-", "").str[:8], format="%Y%m%d") + pd.to_timedelta(d.h.astype(int) - 1, unit="h")
        d["fuel"] = d.fuel.astype(str).str.strip(); d["mwh"] = num(d.mwh); d["cap"] = num(d.cap); G.append(d)
    G = pd.concat(G); assert not G.duplicated(["t", "fuel"]).any()
    M = G.set_index(["t", "fuel"]).mwh.unstack(); K = G.set_index(["t", "fuel"]).cap.unstack(); assert M.index.equals(IDX)
    M = M.fillna(0.0)
    cfe = ["원자력", "태양광", "풍력", "수력", "소수력", "해양에너지", "급전가능 재생에너지"]
    tot = M.drop(columns=["양수", "전기저장장치(비중앙)"]).sum(axis=1)
    # regional solar and wind
    b = "A3_지역별태양광풍력/A3_지역별태양광풍력_시간별_"; S = []
    for s in ("2017-01_to_2023-02", "2023-03_to_05", "2023-06_to_08", "2023-09_to_11"):
        d = a.csv(b + s + "_KPX.csv", low_memory=False); d.columns = ["d", "h", "reg", "solar", "wind"]
        S.append(d.melt(["d", "h", "reg"], var_name="src", value_name="mwh"))
    for s in ("2023-12", "2024", "2025"):
        d = a.csv(b + s + "_KPX.csv"); d.columns = ["d", "h", "reg", "src", "mwh"]
        d["src"] = d.src.str.strip().map({"태양광": "solar", "풍력": "wind"}); S.append(d)
    S = pd.concat(S); S["t"] = pd.to_datetime(S.d.astype(str)) + pd.to_timedelta(S.h.astype(int) - 1, unit="h"); S["mwh"] = num(S.mwh)
    nm = {"경기도": "gyeonggi", "강원도": "gangwon", "충청북도": "chungbuk", "충청남도": "chungnam", "전라북도": "jeonbuk", "전라남도": "jeonnam",
          "경상북도": "gyeongbuk", "경상남도": "gyeongnam", "제주도": "jeju", "제주": "jeju", "육지": "mainland"}
    S["r"] = S.reg.str.strip().replace(nm); S.loc[~S.r.isin(nm.values()), "r"] = "metro"
    long = S[S.src == "solar"].groupby(["t", "r"]).mwh.sum().unstack()
    long.resample("D").sum().to_csv(pathlib.Path(out).with_name("solar_daily_2017_2025.csv"))
    rep["jeonnam_missing_hours"] = int(S[(S.r == "jeonnam") & (S.src == "solar") & (S.t >= IDX[0])].mwh.isna().sum())
    sol = long.reindex(IDX).fillna(0.0)
    wind = S[(S.src == "wind") & (S.r != "jeju")].groupby("t").mwh.sum().reindex(IDX)
    wj = S[(S.src == "wind") & (S.r == "jeju")].groupby("t").mwh.sum().reindex(IDX)
    # solar geometry at 34.8N 126.4E; drop output in fully dark hours (co-located storage)
    ly = np.where(IDX.is_leap_year, 366, 365); g = 2 * np.pi / ly * (IDX.dayofyear.values - 1)
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    de = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    la = np.radians(34.8); ha = np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(la) * np.cos(de)) - np.tan(la) * np.tan(de)))
    sr = (720 - 4 * (126.4 + ha) - eq) / 60 + 9; ss = (720 - 4 * (126.4 - ha) - eq) / 60 + 9; hr = IDX.hour.values
    dark = (hr >= ss) | (hr + 1 <= sr)
    cs = K["태양광"]; Z = pd.DataFrame(index=IDX); Z.index.name = "time_kst"
    for c in ("jeonnam", "jeonbuk", "chungnam", "gyeongbuk", "gyeongnam", "gyeonggi", "gangwon"):
        v = sol[c].where(~dark, 0.0) / cs; Z["sol_" + c] = v * PAR["solar_cf_mean"] / v.mean()
    rep["dark_share"] = {str(y): float(1 - sol.jeonnam.where(~dark, 0.0)[str(y)].sum() / sol.jeonnam[str(y)].sum()) for y in (2023, 2024, 2025)}
    # mainland wind capacity = national wind capacity less Jeju units still reported as wind
    q = wj.resample("QS").sum(); ref = {t.quarter: v for t, v in q.items() if t.year == 2023}
    jc = np.array([423.0 if t < pd.Timestamp("2024-06-01") else 423.0 * min(1.0, q[pd.Timestamp(t.year, 3 * ((t.month - 1) // 3) + 1, 1)] / ref[t.quarter]) for t in IDX])
    Z["wind"] = (wind / (K["풍력"] - jc)).values
    Z["smp"] = smp.values; Z["nuclear_mwh"] = M["원자력"].values; Z["cfe_mwh"] = M[cfe].sum(axis=1).values; Z["total_mwh"] = tot.values
    Z["f_nuc"] = Z.nuclear_mwh / Z.total_mwh; Z["f_all"] = Z.cfe_mwh / Z.total_mwh
    Z["smp25"] = Z.smp * Z.smp["2025"].mean() / Z.smp.groupby(IDX.year).transform("mean")
    # tariff calendar: statutory and substitute holidays are off-peak; temporary holidays are not
    hol = {2023: "0101 0121 0122 0123 0124 0301 0505 0527 0529 0606 0815 0928 0929 0930 1003 1009 1225",
           2024: "0101 0209 0210 0211 0212 0301 0410 0505 0506 0515 0606 0815 0916 0917 0918 1003 1009 1225",
           2025: "0101 0128 0129 0130 0301 0303 0505 0506 0606 0815 1003 1005 1006 1007 1008 1009 1225"}
    H = {pd.Timestamp(f"{y}{x}") for y, v in hol.items() for x in v.split()}
    isH = np.array([t in H for t in IDX.normalize()]) | (IDX.dayofweek == 6); sat = (IDX.dayofweek == 5) & ~isH
    sea = np.where(np.isin(IDX.month, [6, 7, 8]), 0, np.where(np.isin(IDX.month, [11, 12, 1, 2]), 2, 1))
    pk = np.where(sea == 2, np.isin(hr, [9, 10, 11, 16, 17, 18]), np.isin(hr, [11, 13, 14, 15, 16, 17])); off = (hr < 8) | (hr >= 22)
    band = np.where(off, 0, np.where(pk, 2, 1)); band = np.where(sat & (band == 2), 1, band); band = np.where(isH, 0, band)
    T = PAR["retail_tariff"]; add = np.zeros(len(IDX))
    for d, v in T["uniform_increments"]:
        add[IDX >= pd.Timestamp(d)] = v
    sur = T["climate_charge"] + T["fuel_adjustment"]
    for plan in ("III", "II"):
        base = np.array(T["base_2023_01"][plan])[sea, band] + sur
        Z[f"tariff_{plan}"] = base + add; Z[f"tariff25_{plan}"] = base + T["uniform_increments"][-1][1]
    Z["workday"] = (~(isH | (IDX.dayofweek >= 5))).astype(int)
    Z["daytype"] = np.where(isH, 2, np.where(IDX.dayofweek == 5, 1, 0))   # 0 working day, 1 Saturday, 2 Sunday or statutory holiday
    Z["load_flat"] = 10.0; Z = pd.concat([Z, industry_loads(coef)], axis=1)
    assert np.isfinite(Z.values).all()
    Z.index.name = "time_kst"; Z.round(8).to_csv(out)
    rep["annual"] = {str(y): {"nuclear_TWh": Z.nuclear_mwh[str(y)].sum() / 1e6, "cfe_TWh": Z.cfe_mwh[str(y)].sum() / 1e6, "total_TWh": Z.total_mwh[str(y)].sum() / 1e6,
                              "solar_cf": Z.sol_jeonnam[str(y)].mean(), "wind_cf": Z.wind[str(y)].mean(), "smp": Z.smp[str(y)].mean(),
                              "tariff_III": Z.tariff_III[str(y)].mean(), "nuc_share": Z.f_nuc[str(y)].mean()} for y in (2023, 2024, 2025)}
    pathlib.Path(out).with_name("input_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
