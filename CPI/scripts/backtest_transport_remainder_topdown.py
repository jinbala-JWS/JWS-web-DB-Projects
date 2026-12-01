"""
07 교통을 "연료 3품목(휘발유·경유·자동차용LPG)은 오피넷 월평균 회귀로 빼고, 나머지(remainder)만 탑다운"으로
예측하는 방식(사용자 결정 2026-12-02)을 최근 24개월(2024-12~2026-11) 워크포워드로 검증한다.
비교 대상(07 교통 대분류 지수): ① 현행 바텀업(품목별 모델+편향보정, 산술·기하 50:50 집계)
② 순수 탑다운(07 카테고리 자체 계절ETS) ③ remainder 탑다운(계절ETS) ④ remainder 탑다운(비계절ETS)
총지수는 나머지 11개 대분류를 현행 하이브리드 그대로 두고 07만 교체해 비교한다.
※ 특별이슈 override(교통_요금개정_override.csv)는 사후에 알 수 없는 정보라 백테스트에서는 비워 두었다.
   대신 요금 계단 인상이 있던 달의 remainder 오차를 따로 본다.
오피넷 월평균은 해당 월 전체 평균을 쓴다(실전에선 월중 MTD 평균) — 기존 백테스트와 같은 가정.
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

import forecast_september_2026 as fs
from backtest_jan_aug_2026 import bottom_up_for_month, apply_bias_correction_dynamic, top_down_for_month, blend
from hybrid_category_model import bottomup_to_category, combine_hybrid, hybrid_total, category_weights
from residual_topdown import PULLABLE_ITEMS, transport_topdown

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
CAT = "07 교통"
TARGETS = [f"2024-{m:02d}" for m in (12,)] + [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]
FARE_ITEMS = ["시내버스료", "시외버스료", "택시료", "도시철도료", "열차료", "도로통행료"]


def main():
    panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
    panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
    months = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
    opinet_cache = {n: fs.load_opinet_series(f, c) for n, (f, c) in fs.OPINET_REGRESSOR.items()}
    item_selection = fs.load_item_model_selection()
    backtest = pd.read_csv(SCRIPTS / "all_tiers_forecast_vs_actual.csv")
    official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    item_col = official.columns[0]
    official = official.drop_duplicates(subset=item_col, keep="first")
    sel = pd.read_csv(SCRIPTS / "category_method_selection.csv", encoding="utf-8-sig")
    sel_map = dict(zip(sel["분류"], sel["채택방식"]))  # 07은 어느 쪽이든 아래에서 후보값으로 교체한다
    w_cat = category_weights()
    pulled = PULLABLE_ITEMS[CAT]

    def series(name):
        return pd.Series(panel.loc[panel["품목명"] == name, months].iloc[0].astype(float).values, index=months)

    fare_series = {n: series(n) for n in FARE_ITEMS}
    off_total = official.loc[official[item_col] == "0 총지수"].iloc[0]

    rows = []
    for t in TARGETS:
        f = SCRIPTS / f"backtest24m_{t}_bottomup_items.csv"
        if f.exists():
            bu = pd.read_csv(f, encoding="utf-8-sig")
        else:
            bu = bottom_up_for_month(panel, months, opinet_cache, item_selection, t)
            bu = apply_bias_correction_dynamic(bu, t, backtest)
        td = top_down_for_month(official, item_col, months, t)
        td_major = td[td["분류"].str.match(r"^\d\d ")]
        hyb = combine_hybrid(bottomup_to_category(bu, pred_col="pred_corr"), td_major, selection=sel_map)

        res_s = transport_topdown(t, official, item_col, months, panel, opinet_cache, w_cat[CAT], fs.ets_forecast,
                                  fs.regression_forecast, remainder_seasonal=True, use_overrides=False)
        res_n = transport_topdown(t, official, item_col, months, panel, opinet_cache, w_cat[CAT], fs.ets_forecast,
                                  fs.regression_forecast, remainder_seasonal=False, use_overrides=False)
        corr = dict(zip(bu["품목명"], bu["pred_corr"]))
        res_c = transport_topdown(t, official, item_col, months, panel, opinet_cache, w_cat[CAT], fs.ets_forecast,
                                  fs.regression_forecast, remainder_seasonal=True, use_overrides=False,
                                  fuel_forecasts={n: corr[n] for n in pulled})
        act07 = float(official.loc[official[item_col] == CAT, t].iloc[0])
        prev07 = float(official.loc[official[item_col] == CAT, months[months.index(t) - 1]].iloc[0])
        val = {"현행바텀업": hyb.loc[hyb["분류"] == CAT, "바텀업예측"].iloc[0],
               "순수탑다운": hyb.loc[hyb["분류"] == CAT, "탑다운예측"].iloc[0],
               "remainder탑다운(계절)": res_s["탑다운예측"], "remainder탑다운(비계절)": res_n["탑다운예측"],
               "remainder탑다운(계절,연료보정)": res_c["탑다운예측"]}
        act_tot = float(off_total[t])
        row = {"월": t, "실제07": act07, "실제07전월비%": (act07 / prev07 - 1) * 100}
        for k, v in val.items():
            row[f"{k}_오차%"] = (v / act07 - 1) * 100
            h2 = hyb.copy()
            h2.loc[h2["분류"] == CAT, "최종예측"] = v
            row[f"{k}_총지수오차%"] = (hybrid_total(h2) / act_tot - 1) * 100
        # remainder 실제 vs 예측(가중치 W_rem 기준) 및 요금품목 계단 여부
        row["요금품목_최대월변동%"] = max(abs((fare_series[n][t] / fare_series[n][months[months.index(t) - 1]] - 1) * 100) for n in FARE_ITEMS)
        rows.append(row)
        print(t, {k: round(v, 3) for k, v in row.items() if k.endswith("오차%")}, flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(SCRIPTS / "backtest_transport_remainder_topdown.csv", index=False, encoding="utf-8-sig")
    print("\n=== 07 교통 대분류 평균절대오차(%) / 평균오차(%) ===")
    for k in ["현행바텀업", "순수탑다운", "remainder탑다운(계절)", "remainder탑다운(비계절)", "remainder탑다운(계절,연료보정)"]:
        e = out[f"{k}_오차%"]
        print(f"{k:22s} MAE {e.abs().mean():.3f}  bias {e.mean():+.3f}  최대 {e.abs().max():.2f}")
    print("\n=== 총지수(07만 교체, 나머지 현행 하이브리드) MAPE / bias ===")
    for k in ["현행바텀업", "순수탑다운", "remainder탑다운(계절)", "remainder탑다운(비계절)", "remainder탑다운(계절,연료보정)"]:
        e = out[f"{k}_총지수오차%"]
        print(f"07={k:22s} MAPE {e.abs().mean():.4f}  bias {e.mean():+.4f}")
    from scipy.stats import wilcoxon
    a = out["현행바텀업_오차%"].abs(); b = out["remainder탑다운(계절)_오차%"].abs()
    print(f"\nremainder(계절) vs 현행바텀업 07 절대오차: remainder가 더 정확한 달 {(b < a).sum()}/{len(out)}, Wilcoxon p={wilcoxon(a, b).pvalue:.4f}")
    a2 = out["현행바텀업_총지수오차%"].abs(); b2 = out["remainder탑다운(계절)_총지수오차%"].abs()
    print(f"총지수 절대오차: remainder가 더 정확한 달 {(b2 < a2).sum()}/{len(out)}, Wilcoxon p={wilcoxon(a2, b2).pvalue:.4f}")
    step = out["요금품목_최대월변동%"] >= 2
    print(f"\n요금품목(버스·택시·지하철·열차·통행료) 중 하나라도 월 ±2% 이상 움직인 달: {step.sum()}개월")
    print("  그 달 remainder(계절) 07 평균절대오차", round(out.loc[step, "remainder탑다운(계절)_오차%"].abs().mean(), 3),
          "/ 아닌 달", round(out.loc[~step, "remainder탑다운(계절)_오차%"].abs().mean(), 3))


if __name__ == "__main__":
    main()
