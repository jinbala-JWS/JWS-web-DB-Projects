"""
전 대분류 "변동 패턴별 품목 예측 모델" 백테스트 (사용자 요청 2026-12-02).
07 교통에서 한 방식(transport_pattern_model.py)을 나머지 대분류까지 넓혀, 현행 하이브리드(대분류별 바텀업/탑다운 선택,
07은 remainder 탑다운)와 같은 검증 구간·같은 오차 정의로 비교한다.

설계
- 품목 예측: 각 품목을 직전월까지 데이터로 분류(item_pattern.py)하고 후보 예측기 6개(rw, ets_ns, ets_s, mchg_mean, mchg_med, drift12)를 계산.
- 패턴별 예측기 선택: **선택 구간(2022-12~2024-11)** 에서 전 대분류를 합친 가중 평균절대오차가 가장 작은 예측기(품목 451개 풀링).
- 평가: **검증 구간(2024-12~2026-11, 24개월)** — 선택 구간과 겹치지 않음.
- 대분류 합산: 품목 예측의 가중합 증가율(Σw·예측 / Σw·직전)을 공식 대분류 지수 직전값에 곱한다(산술 가중합은 공식 수준과 어긋나 증가율만 사용).
- 실측 투입 7개: 휘발유·경유·등유·자동차용LPG·취사용LPG는 오피넷 회귀, 전세·월세는 기존 바텀업 pred_corr(R-ONE 과거 예측은 백테스트 불가)를 모든 변형에 똑같이 쓴다.
- 기준(현행 하이브리드): 기존 바텀업(편향보정 포함)·카테고리 탑다운을 category_method_selection.csv대로 채택, 07은 remainder 탑다운(계절).
  새 방식에는 편향보정을 넣지 않았다(기준에는 들어 있음) — 새 방식에 불리한 조건.
- 변형 비교: 패턴 모델 / 전 품목 계절ETS 합산 / 전 품목 직전값 / 전 품목 비계절ETS — 개선이 "품목 단위 합산"에서 오는지 "패턴별 선택"에서 오는지 가르기 위함.
오피넷 월평균은 해당 월 전체 평균(기존 백테스트와 같은 가정). 요금 override는 사후정보라 비워 둠.
"""
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import get_context
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

SEL_T = [f"2022-{m:02d}" for m in (12,)] + [f"2023-{m:02d}" for m in range(1, 13)] + [f"2024-{m:02d}" for m in range(1, 12)]
TEST_T = [f"2024-{m:02d}" for m in (12,)] + [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]
EXCLUDE = ["휘발유", "경유", "등유", "자동차용LPG", "취사용LPG", "전세", "월세"]
OPINET5 = ["휘발유", "경유", "등유", "자동차용LPG", "취사용LPG"]
CACHE = SCRIPTS / "backtest_pattern_all_cache.csv"
BASE = SCRIPTS / "backtest_pattern_all_baseline.csv"
from fetch_kosis_cpi import MAJOR
from forecast_monthly import lower_priority
CATS = list(MAJOR.values())

_G = {}


def _load():
    if _G:
        return _G
    import forecast_september_2026 as fs
    lower_priority()
    panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
    panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
    months = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
    _G.update(fs=fs, panel=panel, months=months)
    return _G


def month_task(t):
    """한 달(t)에 대해 비제외 품목 전부의 패턴·후보 예측치."""
    from item_pattern import classify
    from transport_pattern_model import candidate_forecasts
    g = _load()
    panel, months, fs = g["panel"], g["months"], g["fs"]
    train = [c for c in months if c < t]
    rows = []
    for _, r in panel.iterrows():
        if r["품목명"] in EXCLUDE:
            continue
        s = pd.Series(r[months].astype(float).values, index=months)
        h = s[train]
        if h.dropna().empty or pd.isna(s[t]):
            continue
        row = {"월": t, "품목코드": r["품목코드"], "품목명": r["품목명"], "가중치": r["가중치"], "패턴": classify(h),
               "직전": float(h.iloc[-1]), "실제": float(s[t])}
        row.update(candidate_forecasts(h, t, fs.ets_forecast))
        rows.append(row)
    return rows


def build_cache():
    with get_context("spawn").Pool(4) as pool:
        out = []
        for i, rows in enumerate(pool.imap(month_task, SEL_T + TEST_T)):
            out += rows
            print("cache", i + 1, "/", len(SEL_T + TEST_T), flush=True)
    df = pd.DataFrame(out)
    df.to_csv(CACHE, index=False, encoding="utf-8-sig")
    return df


def build_baseline():
    """현행 하이브리드 기준값 + 제외 7개 품목 예측(오피넷 회귀·전세월세 바텀업 pred_corr)."""
    from backtest_jan_aug_2026 import bottom_up_for_month, apply_bias_correction_dynamic, top_down_for_month
    from hybrid_category_model import bottomup_to_category, combine_hybrid, official_prev
    from residual_topdown import transport_topdown
    g = _load()
    fs, panel, months = g["fs"], g["panel"], g["months"]
    opinet_cache = {n: fs.load_opinet_series(f, c) for n, (f, c) in fs.OPINET_REGRESSOR.items()}
    item_selection = fs.load_item_model_selection()
    backtest = pd.read_csv(SCRIPTS / "all_tiers_forecast_vs_actual.csv")
    official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    ic = official.columns[0]
    official = official.drop_duplicates(subset=ic, keep="first")
    sel = pd.read_csv(SCRIPTS / "category_method_selection.csv", encoding="utf-8-sig")
    sel_map = dict(zip(sel["분류"], sel["채택방식"]))
    rows, exrows, burows = [], [], []
    for t in TEST_T:  # 선택 구간은 캐시(품목 후보예측)만 쓰므로 기준값이 필요 없다
        train = [c for c in months if c < t]
        bu = bottom_up_for_month(panel, months, opinet_cache, item_selection, t)
        bu = apply_bias_correction_dynamic(bu, t, backtest)
        if t in TEST_T:
            td = top_down_for_month(official, ic, months, t)
            td_major = td[td["분류"].str.match(r"^\d\d ")]
            _, cat_prev = official_prev(official, ic, train[-1])
            hyb = combine_hybrid(bottomup_to_category(bu, "pred_corr", cat_prev), td_major, selection=sel_map)
            res = transport_topdown(t, official, ic, months, panel, opinet_cache, fs.ets_forecast,
                                    fs.regression_forecast, remainder_seasonal=True, use_overrides=False)
            hyb.loc[hyb["분류"] == "07 교통", "최종예측"] = res["탑다운예측"]
            for n07, v07 in bottomup_to_category(bu, "pred_corr", cat_prev).set_index("분류")["바텀업예측"].items():
                burows.append({"월": t, "분류": n07, "바텀업": v07})
            for _, r in hyb.iterrows():
                rows.append({"월": t, "분류": r["분류"], "기준예측": r["최종예측"], "채택방식": r["채택방식"], "가중치": r["가중치"]})
        # 제외 7개 품목의 예측(모든 변형 공통)
        for n in EXCLUDE:
            s = pd.Series(panel.loc[panel["품목명"] == n, months].iloc[0].astype(float).values, index=months)
            if n in OPINET5:
                ext = opinet_cache[n]
                fc = fs.regression_forecast(s[train], ext[ext.index.isin(train)], ext.get(t, np.nan))
            else:
                fc = float(bu.loc[bu["품목명"] == n, "pred_corr"].iloc[0])
            exrows.append({"월": t, "품목명": n, "품목코드": panel.loc[panel["품목명"] == n, "품목코드"].iloc[0],
                           "가중치": panel.loc[panel["품목명"] == n, "가중치"].iloc[0], "직전": float(s[train[-1]]),
                           "실제": float(s[t]), "예측": fc})
        print("baseline", t, flush=True)
    pd.DataFrame(rows).to_csv(BASE, index=False, encoding="utf-8-sig")
    pd.DataFrame(burows).to_csv(SCRIPTS / "backtest_pattern_all_bottomup.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(exrows).to_csv(SCRIPTS / "backtest_pattern_all_excluded.csv", index=False, encoding="utf-8-sig")


def analyze():
    from transport_pattern_model import CANDIDATES
    cache = pd.read_csv(CACHE, encoding="utf-8-sig")
    base = pd.read_csv(BASE, encoding="utf-8-sig")
    ex = pd.read_csv(SCRIPTS / "backtest_pattern_all_excluded.csv", encoding="utf-8-sig")
    off = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    ic = off.columns[0]
    off = off.drop_duplicates(subset=ic, keep="first").set_index(ic)
    months = sorted([c for c in off.columns if c[:2] in ("19", "20")])
    cache["대분류"] = cache["품목코드"].str[0].map(dict(zip("ABCDEFGHIJKL", CATS)))
    ex["대분류"] = ex["품목코드"].str[0].map(dict(zip("ABCDEFGHIJKL", CATS)))

    # ---- 패턴별 예측기 선택(전 대분류 풀링, 선택 구간) ----
    for c in CANDIDATES:
        cache[f"e_{c}"] = (cache[c] / cache["실제"] - 1).abs() * 100 * cache["가중치"]
    sp = cache[cache["월"].isin(SEL_T)]
    score = sp.groupby("패턴")[[f"e_{c}" for c in CANDIDATES]].sum().div(sp.groupby("패턴")["가중치"].sum(), axis=0)
    score.columns = CANDIDATES
    chosen = score.idxmin(axis=1)
    print("=== 선택 구간(2022-12~2024-11) 패턴별 가중 평균절대오차(%) — 전 대분류 풀링 ===")
    print(score.round(3).to_string())
    print("선택:", dict(chosen))
    tp = cache[cache["월"].isin(TEST_T)]
    score_t = tp.groupby("패턴")[[f"e_{c}" for c in CANDIDATES]].sum().div(tp.groupby("패턴")["가중치"].sum(), axis=0)
    score_t.columns = CANDIDATES
    print("\n=== 검증 구간(2024-12~2026-11) 패턴별 가중 평균절대오차(%) ===")
    print(score_t.round(3).to_string())
    pd.DataFrame({"패턴": chosen.index, "예측기": chosen.values}).to_csv(SCRIPTS / "pattern_model_selection_all.csv", index=False, encoding="utf-8-sig")
    score.to_csv(SCRIPTS / "pattern_model_selection_score_sel.csv", encoding="utf-8-sig")
    score_t.to_csv(SCRIPTS / "pattern_model_selection_score_test.csv", encoding="utf-8-sig")

    variants = {"패턴모델": lambda r: chosen[r["패턴"]], "전품목_계절ETS": lambda r: "ets_s",
                "전품목_비계절ETS": lambda r: "ets_ns", "전품목_직전값": lambda r: "rw"}
    res = []
    for t in TEST_T:
        prev = months[months.index(t) - 1]
        c_t = cache[cache["월"] == t]
        e_t = ex[ex["월"] == t]
        for cat in CATS:
            cg, eg = c_t[c_t["대분류"] == cat], e_t[e_t["대분류"] == cat]
            act = float(off.loc[cat, t])
            rec = {"월": t, "분류": cat, "실제": act}
            for k, fn in variants.items():
                pred = np.array([r[fn(r)] for _, r in cg.iterrows()])
                num = (cg["가중치"].values * pred).sum() + (eg["가중치"] * eg["예측"]).sum()
                den = (cg["가중치"].values * cg["직전"].values).sum() + (eg["가중치"] * eg["직전"]).sum()
                rec[k] = float(off.loc[cat, prev]) * num / den
            res.append(rec)
    R = pd.DataFrame(res).merge(base[["월", "분류", "기준예측", "채택방식", "가중치"]], on=["월", "분류"])
    R.to_csv(SCRIPTS / "backtest_pattern_all_category.csv", index=False, encoding="utf-8-sig")
    names = ["기준예측"] + list(variants)
    for k in names:
        R[f"오차_{k}"] = (R[k] / R["실제"] - 1) * 100

    print("\n=== 대분류별 검증(24개월) MAE% — 기준(현행 하이브리드) vs 패턴모델 vs 전품목 계절ETS ===")
    rows = []
    for cat in CATS:
        g = R[R["분류"] == cat]
        a, b = g["오차_기준예측"].abs(), g["오차_패턴모델"].abs()
        try:
            p = wilcoxon(a, b).pvalue
        except ValueError:
            p = np.nan
        rows.append({"분류": cat, "현행채택": g["채택방식"].iloc[0], "기준MAE": a.mean(), "패턴모델MAE": b.mean(),
                     "계절ETS합산MAE": g["오차_전품목_계절ETS"].abs().mean(), "직전값MAE": g["오차_전품목_직전값"].abs().mean(),
                     "기준bias": g["오차_기준예측"].mean(), "패턴모델bias": g["오차_패턴모델"].mean(),
                     "패턴이더정확한달": int((b < a).sum()), "Wilcoxon_p": p})
    C = pd.DataFrame(rows)
    C.to_csv(SCRIPTS / "backtest_pattern_all_category_summary.csv", index=False, encoding="utf-8-sig")
    print(C.round(3).to_string(index=False))

    # ---- 총지수: 12개 대분류를 가중산술평균 ----
    tot_act = off.loc["0 총지수", TEST_T].astype(float)
    print("\n=== 총지수(대분류 가중산술평균) 검증 24개월 ===")
    tot = {}
    # 총지수 직접 오차: 가중평균 수준 대신 증가율 방식(대분류 지수 수준 차 보정): 예측총지수 = 직전 총지수 × Σ w·예측/Σ w·직전대분류
    for k in names:
        pv = R.pivot_table(index="월", columns="분류", values=k)
        w = R.groupby("분류")["가중치"].first()
        prevs = pd.DataFrame({t: [float(off.loc[c, months[months.index(t) - 1]]) for c in CATS] for t in TEST_T}, index=CATS).T
        growth = (pv[CATS] * w[CATS]).sum(axis=1) / (prevs * w[CATS]).sum(axis=1)
        pred = growth * pd.Series({t: float(off.loc["0 총지수", months[months.index(t) - 1]]) for t in TEST_T})
        err = (pred / tot_act - 1) * 100
        tot[k] = err
        print(f"{k:14s} MAPE {err.abs().mean():.4f}  bias {err.mean():+.4f}  최대 {err.abs().max():.3f}")
    pd.DataFrame(tot).to_csv(SCRIPTS / "backtest_pattern_all_total.csv", encoding="utf-8-sig")
    a, b = tot["기준예측"].abs(), tot["패턴모델"].abs()
    print(f"총지수: 패턴모델이 기준보다 더 정확한 달 {(b < a).sum()}/{len(a)}, Wilcoxon p={wilcoxon(a, b).pvalue:.4f}")
    a2 = tot["전품목_계절ETS"].abs()
    print(f"총지수: 패턴모델 vs 전품목 계절ETS 더 정확한 달 {(b < a2).sum()}/{len(a)}, Wilcoxon p={wilcoxon(b, a2).pvalue:.4f}")


if __name__ == "__main__":
    if not CACHE.exists():
        build_cache()
    if not BASE.exists():
        build_baseline()
    analyze()
