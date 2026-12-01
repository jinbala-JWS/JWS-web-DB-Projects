"""
07 교통(대분류)의 계절성 점검 — 연료 3품목(휘발유·경유·자동차용LPG)을 뺀 remainder와 개별 품목의 월별 패턴.
월별 평균 전월비(%)에서 전체 평균을 뺀 값(=그 달에만 나타나는 추가 변동)과, 월 더미가 월변동의 몇 %를
설명하는지(R², 표본 2015-01~2026-11) 본다. 결과: transport_seasonality_{remainder,items}.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

from residual_topdown import PULLABLE_ITEMS, build_remainder_series

SCRIPTS = Path(__file__).resolve().parent
START = "2015-01"

panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
months = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
item_col = official.columns[0]
official = official.drop_duplicates(subset=item_col, keep="first")
ser = lambda n: pd.Series(panel.loc[panel["품목명"] == n, months].iloc[0].astype(float).values, index=months)

cat = pd.Series(official.loc[official[item_col] == "07 교통", months].iloc[0].astype(float).values, index=months)
W_CAT = 110.6
pulled = PULLABLE_ITEMS["07 교통"]
rem, w_rem = build_remainder_series(cat, W_CAT, {n: ser(n) for n in pulled}, pulled)


def month_effect(s: pd.Series):
    mom = (s.pct_change() * 100).loc[START:].dropna()
    cm = mom.index.str[5:7].astype(int)
    df = pd.DataFrame({"mom": mom.values, "m": cm})
    mean_by = df.groupby("m")["mom"].mean()
    eff = mean_by - df["mom"].mean()
    ss_tot = ((df["mom"] - df["mom"].mean()) ** 2).sum()
    ss_res = ((df["mom"] - df["m"].map(mean_by)) ** 2).sum()
    n_per = df.groupby("m")["mom"].count().mean()
    r2 = 1 - ss_res / ss_tot
    adj = 1 - (1 - r2) * (len(df) - 1) / (len(df) - 12)
    return eff, r2, adj, df["mom"].mean(), df["mom"].std()


eff, r2, adj, mu, sd = month_effect(rem)
print(f"[remainder: 07 교통 - 휘발유·경유·LPG, 가중치 {w_rem:.1f}] 월평균 전월비 {mu:+.3f}%, 표준편차 {sd:.3f}%p, 월더미 R²={r2:.3f} (조정 {adj:.3f})")
print("월별 추가효과(%p):", " ".join(f"{m}월 {v:+.2f}" for m, v in eff.items()))
pd.DataFrame({"월": eff.index, "추가효과_pp": eff.values}).to_csv(SCRIPTS / "transport_seasonality_remainder.csv", index=False, encoding="utf-8-sig")

effg, r2g, adjg, mug, sdg = month_effect(ser("휘발유"))
print(f"[휘발유 CPI] 월더미 R²={r2g:.3f} (조정 {adjg:.3f}) 표준편차 {sdg:.2f}%p | 추가효과 범위 {effg.min():+.2f}~{effg.max():+.2f}")

rows = []
tier = panel[panel["품목코드"].str.startswith("G")]
for _, r in tier.iterrows():
    n = r["품목명"]
    if n in pulled:
        continue
    e, r2i, adji, mui, sdi = month_effect(ser(n))
    rows.append({"품목": n, "가중치": r["가중치"], "Tier": r["Tier"], "월변동표준편차%": sdi, "월더미_R2": r2i, "조정R2": adji,
                 "최대상승월": int(e.idxmax()), "최대상승_pp": e.max(), "최대하락월": int(e.idxmin()), "최대하락_pp": e.min()})
it = pd.DataFrame(rows).sort_values("조정R2", ascending=False)
it.to_csv(SCRIPTS / "transport_seasonality_items.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(it[it["가중치"] >= 0.5].head(10).round(3).to_string(index=False))
print("가중치 >=1 인 비연료 교통 품목 중 조정R2>0.2:", (it[it["가중치"] >= 1]["조정R2"] > 0.2).sum(), "/", (it["가중치"] >= 1).sum())
