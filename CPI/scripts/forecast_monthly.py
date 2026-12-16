"""
월별 CPI 예측 — 현행 하이브리드 vs 품목 패턴모델 병행 (2026-12-02 작성, 2026-12-17 월 일반화).

같은 입력으로 두 모델을 동시에 돌려 나란히 기록한다.
  A. 현행 하이브리드(공식): 바텀업(품목별 자동선택·이상치보정) → 편향보정 → 탑다운 → 하이브리드 결합
     + 04 전세·월세 R-ONE remainder 탑다운 + 07 교통 remainder 탑다운(연료=오피넷 회귀).
  B. 품목 패턴모델(item_pattern_model.forecast_items; 규칙은 품목_변동패턴_분석.md §11):
     실측항목=실측, 계단형·계절형=동월 전월비 중앙값, 급변형·점프혼재형=직전값(+기사 override), 추세형=비계절ETS.

대상월은 --month(기본: 패널에 있는 마지막 실적월의 다음 달). 데이터 갱신까지 한 번에 하려면 run_cpi_forecast.py를 쓴다.
결과는 shadow_log_pattern_vs_hybrid.csv에 (실행일시, 대상월, 회차)별로 누적한다. `--evaluate`는 실제 지수가 있는 달의 오차를 채운다.

전세·월세(R-ONE): t월 CPI는 (t-1)월 R-ONE을 1개월 시차 회귀(rone_vs_cpi_monthly.csv, CPI_t ~ RONE_{t-1})에 대입한다.
(t-1)월 R-ONE이 아직 없으면 가장 최근 실측이 유지된다고 가정한 잠정치를 쓴다(--rone 전세=..,월세=..로 덮어쓰기 가능).

사용:  python forecast_monthly.py [--month 2026-12] [--stage 20일] [--rone 전세=0.31,월세=0.42] [--no-log]
       python forecast_monthly.py --evaluate
"""
import argparse
import ctypes
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_september_2026 as fs
from backtest_jan_aug_2026 import (
    bottom_up_for_month, apply_bias_correction_dynamic, top_down_for_month, blend,
)
from hybrid_category_model import bottomup_to_category, combine_hybrid, hybrid_total, category_weights
from residual_topdown import PULLABLE_ITEMS, residual_topdown_for_category, transport_topdown
from item_pattern_model import forecast_items

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
TARGET = PREV = YEAR_AGO = None


def shift_month(m: str, k: int) -> str:
    y, mm = int(m[:4]), int(m[5:7])
    t = y * 12 + mm - 1 + k
    return f"{t // 12}-{t % 12 + 1:02d}"


def set_target(month: str):
    global TARGET, PREV, YEAR_AGO
    TARGET, PREV, YEAR_AGO = month, shift_month(month, -1), shift_month(month, -12)
SHADOW_LOG = SCRIPTS / "shadow_log_pattern_vs_hybrid.csv"
CATS = ["01 식료품 및 비주류음료", "02 주류 및 담배", "03 의류 및 신발", "04 주택, 수도, 전기 및 연료",
        "05 가정용품 및 가사 서비스", "06 보건", "07 교통", "08 통신", "09 오락 및 문화", "10 교육",
        "11 음식 및 숙박", "12 기타 상품 및 서비스"]


def lower_priority():
    """라이브 KIS 프로세스 보호: 이 프로세스를 Idle 우선순위로(Windows)."""
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    except Exception:
        pass


def rone_forecast(panel, month_cols, overrides: dict = None):
    """전세·월세 대상월 예측치와 사용한 R-ONE 입력/회귀계수. 반환: ({품목: 예측치}, 메모 dict)."""
    r = pd.read_csv(SCRIPTS / "rone_vs_cpi_monthly.csv", encoding="utf-8-sig")
    out, memo = {}, {}
    for n in ("전세", "월세"):
        s = pd.Series(panel.loc[panel["품목명"] == n, month_cols].iloc[0].astype(float).values, index=month_cols)
        col_r, col_c = f"RONE_{n}", f"CPI_{n}"
        rr = r.set_index("년월")
        # (RONE_{t-1}, CPI_t) 쌍: CSV의 같은 행은 t월 CPI변동과 t월 R-ONE이므로 R-ONE을 한 행 뒤로 민다
        x = rr[col_r].values[:-1].astype(float)
        y = rr[col_c].values[1:].astype(float)
        last_rone_month = rr.index[-1]
        cpi_prev = (s[PREV] / s[month_cols[month_cols.index(PREV) - 1]] - 1) * 100
        if last_rone_month == month_cols[month_cols.index(PREV) - 1] and rr.index[-1] != PREV:
            # CSV 마지막 행(t-2월)의 R-ONE과 (t-1)월 CPI 변동의 쌍을 추가
            x = np.append(x, float(rr[col_r].iloc[-1]))
            y = np.append(y, cpi_prev)
        slope, icpt = np.polyfit(x, y, 1)
        if overrides and n in overrides:
            rone_nov, src = float(overrides[n]), f"사용자 입력({PREV} R-ONE)"
        elif PREV in rr.index:
            rone_nov, src = float(rr.loc[PREV, col_r]), f"{PREV} R-ONE 실측"
        else:
            rone_nov, src = float(rr[col_r].iloc[-1]), f"잠정: {last_rone_month} R-ONE 유지 가정({PREV}분 미발표)"
        pct = icpt + slope * rone_nov
        out[n] = float(s[PREV] * (1 + pct / 100))
        memo[n] = {"R-ONE입력%": rone_nov, "근거": src, "slope": slope, "intercept": icpt, "n": len(x), "예측전월비%": pct}
    return out, memo


def run_hybrid(panel, month_cols, official, item_col, opinet_cache, rone_fc):
    """현행 하이브리드(forecast_november_2026.py 구조) + 07 교통 remainder 탑다운."""
    item_selection = fs.load_item_model_selection()
    backtest = pd.read_csv(SCRIPTS / "all_tiers_forecast_vs_actual.csv")
    bu = bottom_up_for_month(panel, month_cols, opinet_cache, item_selection, TARGET)
    bu = apply_bias_correction_dynamic(bu, TARGET, backtest)
    bu.to_csv(SCRIPTS / f"forecast_{TARGET}_bottomup_items.csv", index=False, encoding="utf-8-sig")
    bu_total = blend(bu["pred_corr"].values, bu["가중치"].values)
    td = top_down_for_month(official, item_col, month_cols, TARGET)
    td_total = td.loc[td["분류"] == "총지수", "탑다운예측"].iloc[0]
    td_major = td[td["분류"].str.match(r"^\d\d ")].copy()
    w_cat = category_weights()
    panel_series = {n: pd.Series(panel.loc[panel["품목명"] == n, month_cols].iloc[0].astype(float).values, index=month_cols)
                    for n in rone_fc}
    res = residual_topdown_for_category("04 주택, 수도, 전기 및 연료", official, item_col, month_cols, TARGET,
                                        w_cat["04 주택, 수도, 전기 및 연료"], panel_series, rone_fc, fs.ets_forecast)
    td_major.loc[td_major["분류"] == "04 주택, 수도, 전기 및 연료", "탑다운예측"] = res["탑다운예측"]
    cat_sel = pd.read_csv(SCRIPTS / "category_method_selection.csv", encoding="utf-8-sig")
    hybrid = combine_hybrid(bottomup_to_category(bu, pred_col="pred_corr"), td_major,
                            selection=dict(zip(cat_sel["분류"], cat_sel["채택방식"]))).sort_values("분류")
    t07 = transport_topdown(TARGET, official, item_col, month_cols, panel, opinet_cache, w_cat["07 교통"],
                            fs.ets_forecast, fs.regression_forecast, remainder_seasonal=True, use_overrides=True)
    hybrid.loc[hybrid["분류"] == "07 교통", "최종예측"] = t07["탑다운예측"]
    return hybrid, hybrid_total(hybrid), bu_total, td_total


def run_stage(args):
    lower_priority()
    panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
    panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
    month_cols = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
    set_target(args.month or shift_month(month_cols[-1], 1))
    assert PREV in month_cols, f"{PREV} 실적이 패널에 없음 - fetch_kosis_cpi.py 먼저 실행"
    assert TARGET not in month_cols, f"{TARGET} 실적이 이미 패널에 있음 - 예측이 아니라 검증 단계"
    opinet_cache = {n: fs.load_opinet_series(f, c) for n, (f, c) in fs.OPINET_REGRESSOR.items()}
    official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    item_col = official.columns[0]
    official = official.drop_duplicates(subset=item_col, keep="first")

    ov = dict(kv.split("=") for kv in args.rone.split(",")) if args.rone else None
    rone_fc, memo = rone_forecast(panel, month_cols, ov)
    for n, m in memo.items():
        print(f"R-ONE {n}: 입력 {m['R-ONE입력%']:.2f}% ({m['근거']}), 회귀 n={m['n']} slope={m['slope']:.4f} "
              f"intercept={m['intercept']:.4f} -> {TARGET} 전월비 {m['예측전월비%']:+.3f}% = {rone_fc[n]:.3f}")

    hybrid, hyb_total, bu_total, td_total = run_hybrid(panel, month_cols, official, item_col, opinet_cache, rone_fc)

    pm = forecast_items(TARGET, panel, official, item_col, month_cols, opinet_cache, fs.ets_forecast,
                        fs.regression_forecast, rone_forecast=rone_fc)
    items, cats, pm_total = pm["품목"], pm["대분류"], pm["총지수"]
    items.to_csv(SCRIPTS / f"forecast_{TARGET}_pattern_items.csv", index=False, encoding="utf-8-sig")

    prev_tot = float(official.loc[official[item_col] == "0 총지수", PREV].iloc[0])
    ago_tot = float(official.loc[official[item_col] == "0 총지수", YEAR_AGO].iloc[0])
    print(f"\n총지수 {PREV} 실제 {prev_tot:.2f}")
    for name, v in [("바텀업", bu_total), ("탑다운", td_total), ("현행 하이브리드", hyb_total), ("패턴모델", pm_total)]:
        print(f"  {name:12s} {v:8.3f}  전월비 {(v / prev_tot - 1) * 100:+.3f}%  전년비 {(v / ago_tot - 1) * 100:+.2f}%")
    print(f"  패턴모델 − 하이브리드 = {pm_total - hyb_total:+.3f}")

    h = hybrid.set_index("분류")["최종예측"]
    c = cats.set_index("분류")["예측"]
    cmp = pd.DataFrame({"직전 실제": [float(official.loc[official[item_col] == k, PREV].iloc[0]) for k in CATS],
                        "현행하이브리드": [h[k] for k in CATS], "패턴모델": [c[k] for k in CATS]}, index=CATS)
    cmp["차이(패턴-현행)"] = cmp["패턴모델"] - cmp["현행하이브리드"]
    print("\n" + cmp.round(3).to_string())
    print("\n패턴모델 품목 패턴 분포:", items["패턴"].value_counts().to_dict())
    big = items.assign(ctb=(items["가중치"] * (items["예측"] - items["직전"]))).sort_values("ctb", key=abs, ascending=False)
    print("패턴모델 전월 대비 기여 상위 8 품목(가중치×변화):")
    print(big[["품목명", "패턴", "예측기", "직전", "예측", "ctb"]].head(8).round(3).to_string(index=False))

    if not args.no_log:
        row = {"실행일시": datetime.now().strftime("%Y-%m-%d %H:%M"), "대상월": TARGET, "회차": args.stage,
               "직전실제": prev_tot, "현행하이브리드": hyb_total, "패턴모델": pm_total,
               "바텀업": bu_total, "탑다운": td_total,
               "전세예측": rone_fc["전세"], "월세예측": rone_fc["월세"],
               "R-ONE근거": memo["전세"]["근거"], "실제": np.nan, "현행오차%": np.nan, "패턴오차%": np.nan}
        for k in CATS:
            row[f"{k}|현행"] = h[k]
            row[f"{k}|패턴"] = c[k]
        df = pd.DataFrame([row])
        if SHADOW_LOG.exists():
            old = pd.read_csv(SHADOW_LOG, encoding="utf-8-sig")
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(SHADOW_LOG, index=False, encoding="utf-8-sig")
        print(f"\n병행 로그 기록: {SHADOW_LOG.name} (누적 {len(df)}행)")

    return {"target": TARGET, "prev": PREV, "prev_total": prev_tot, "ago_total": ago_tot,
            "hybrid_total": hyb_total, "pattern_total": pm_total, "table": cmp, "rone_fc": rone_fc, "rone_memo": memo,
            "items": items}


def evaluate():
    """로그의 실제값/오차 열을 공식 지수로 채운다(대상월 실적이 official에 있을 때)."""
    if not SHADOW_LOG.exists():
        print("로그 없음")
        return
    lg = pd.read_csv(SHADOW_LOG, encoding="utf-8-sig")
    off = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    ic = off.columns[0]
    off = off.drop_duplicates(subset=ic, keep="first").set_index(ic)
    for i, r in lg.iterrows():
        t = r["대상월"]
        if t in off.columns and pd.notna(off.loc["0 총지수", t]):
            a = float(off.loc["0 총지수", t])
            lg.loc[i, "실제"] = a
            lg.loc[i, "현행오차%"] = (r["현행하이브리드"] / a - 1) * 100
            lg.loc[i, "패턴오차%"] = (r["패턴모델"] / a - 1) * 100
    lg.to_csv(SHADOW_LOG, index=False, encoding="utf-8-sig")
    show = lg[["대상월", "회차", "현행하이브리드", "패턴모델", "실제", "현행오차%", "패턴오차%"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="", help="대상월 YYYY-MM (기본: 마지막 실적월의 다음 달)")
    ap.add_argument("--stage", default="초기", help="초기/상반월/20일/월말확정")
    ap.add_argument("--rone", default="", help="직전월 R-ONE 전월비(%%): 전세=0.31,월세=0.42")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    evaluate() if a.evaluate else run_stage(a)
