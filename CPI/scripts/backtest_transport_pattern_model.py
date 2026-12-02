"""
07 교통 변동 패턴별 품목 예측 모델(transport_pattern_model.py) 백테스트.
- 선택 구간(2022-12~2024-11, 24개월)에서 패턴별로 가중 평균절대오차가 가장 작은 예측기를 고르고(transport_pattern_model_selection.csv),
- 검증 구간(2024-12~2026-11, 24개월 = 기존 remainder 탑다운 검증과 같은 구간)에서 07 교통 대분류 오차를 기존 방식과 비교한다.
선택 구간과 검증 구간이 겹치지 않아 선택에 쓴 데이터로 성능을 재지 않는다.
분류는 각 달 직전까지의 데이터만으로 매번 다시 한다(미래정보 없음). 오피넷 월평균은 해당 월 전체 평균(기존 백테스트와 같은 가정),
요금 override는 사후정보라 비어 있다.
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

import forecast_september_2026 as fs
from residual_topdown import PULLABLE_ITEMS
from transport_overrides import transport_weights
from transport_pattern_model import classify_pattern, candidate_forecasts, CANDIDATES, FUEL, SELECTION_CSV

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
SEL_T = [f"2022-{m:02d}" for m in (12,)] + [f"2023-{m:02d}" for m in range(1, 13)] + [f"2024-{m:02d}" for m in range(1, 12)]
TEST_T = [f"2024-{m:02d}" for m in (12,)] + [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]
CACHE = SCRIPTS / "backtest_transport_pattern_cache.csv"


def build_cache(panel, months, opinet_cache):
    w = transport_weights()
    rows = []
    for t in SEL_T + TEST_T:
        train = [c for c in months if c < t]
        prev = train[-1]
        for n, wi in w.items():
            s = pd.Series(panel.loc[panel["품목명"] == n, months].iloc[0].astype(float).values, index=months)
            act, x_prev = float(s[t]), float(s[prev])
            if n in FUEL:
                ext = opinet_cache[n]
                f = fs.regression_forecast(s[train], ext[ext.index.isin(train)], ext.get(t, np.nan))
                rows.append({"월": t, "품목": n, "가중치": wi, "패턴": "연료", "직전": x_prev, "실제": act, "regression": f})
                continue
            pat = classify_pattern(n, s[train])
            r = {"월": t, "품목": n, "가중치": wi, "패턴": pat, "직전": x_prev, "실제": act}
            r.update(candidate_forecasts(s[train], t, fs.ets_forecast))
            rows.append(r)
        print("cache", t, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CACHE, index=False, encoding="utf-8-sig")
    return df


def aggregate(df, official07, months, choose):
    """choose(row) -> 예측기 컬럼명. 월별 07 예측치(공식 직전값 × 가중합 증가율)와 오차%."""
    out = []
    for t, g in df.groupby("월"):
        pred = np.array([r["regression"] if r["패턴"] == "연료" else r[choose(r)] for _, r in g.iterrows()])
        growth = (g["가중치"].values * pred).sum() / (g["가중치"].values * g["직전"].values).sum()
        prev = months[months.index(t) - 1]
        p07 = official07[prev] * growth
        out.append({"월": t, "예측": p07, "실제": official07[t], "오차%": (p07 / official07[t] - 1) * 100})
    return pd.DataFrame(out)


def main():
    panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
    panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
    months = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
    opinet_cache = {n: fs.load_opinet_series(f, c) for n, (f, c) in fs.OPINET_REGRESSOR.items()}
    official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    ic = official.columns[0]
    official = official.drop_duplicates(subset=ic, keep="first")
    off07 = official.loc[official[ic] == "07 교통", months].iloc[0].astype(float)
    cache = pd.read_csv(CACHE, encoding="utf-8-sig") if CACHE.exists() else build_cache(panel, months, opinet_cache)

    # ---- 패턴별 선택(선택 구간) ----
    nf = cache[cache["패턴"] != "연료"].copy()
    for c in CANDIDATES:
        nf[f"e_{c}"] = (nf[c] / nf["실제"] - 1).abs() * 100 * nf["가중치"]
    sel_part = nf[nf["월"].isin(SEL_T)]
    wsum = sel_part.groupby("패턴")["가중치"].sum()
    score = sel_part.groupby("패턴")[[f"e_{c}" for c in CANDIDATES]].sum().div(wsum, axis=0)
    score.columns = CANDIDATES
    print("=== 선택 구간(2022-12~2024-11) 패턴별 가중 평균절대오차(%) ===")
    print(score.round(3).to_string())
    chosen = score.idxmin(axis=1)
    sel = pd.DataFrame({"패턴": chosen.index, "예측기": chosen.values})
    print("\n선택:", dict(chosen))
    sel.to_csv(SELECTION_CSV, index=False, encoding="utf-8-sig")

    # ---- 검증 구간 ----
    test = cache[cache["월"].isin(TEST_T)]
    tp = nf[nf["월"].isin(TEST_T)]
    wsum_t = tp.groupby("패턴")["가중치"].sum()
    score_t = tp.groupby("패턴")[[f"e_{c}" for c in CANDIDATES]].sum().div(wsum_t, axis=0)
    score_t.columns = CANDIDATES
    print("\n=== 검증 구간(2024-12~2026-11) 패턴별 가중 평균절대오차(%) — 선택값 확인용 ===")
    print(score_t.round(3).to_string())
    print("패턴별 품목수·월평균:", tp.groupby("패턴")["품목"].nunique().to_dict())

    variants = {
        "패턴모델(선택구간 결정)": lambda r: chosen[r["패턴"]],
        "전품목 rw(직전값)": lambda r: "rw",
        "전품목 ets_s": lambda r: "ets_s",
        "전품목 ets_ns": lambda r: "ets_ns",
    }
    res = {k: aggregate(test, off07, months, f) for k, f in variants.items()}
    prior = pd.read_csv(SCRIPTS / "backtest_transport_remainder_topdown.csv", encoding="utf-8-sig")
    base_rem = prior.set_index("월")["remainder탑다운(계절)_오차%"]
    base_bu = prior.set_index("월")["현행바텀업_오차%"]
    print("\n=== 07 교통 대분류 검증(24개월) MAE / bias / 최대 ===")
    for k, d in res.items():
        e = d["오차%"]
        print(f"{k:24s} MAE {e.abs().mean():.3f}  bias {e.mean():+.3f}  최대 {e.abs().max():.2f}")
    for k, e in [("기존 remainder탑다운(계절)", base_rem), ("현행 바텀업", base_bu)]:
        print(f"{k:24s} MAE {e.abs().mean():.3f}  bias {e.mean():+.3f}  최대 {e.abs().max():.2f}")
    a = res["패턴모델(선택구간 결정)"].set_index("월")["오차%"].abs()
    b = base_rem.reindex(a.index).abs()
    print(f"\n패턴모델이 기존 remainder보다 더 정확한 달 {(a < b).sum()}/{len(a)}, Wilcoxon p={wilcoxon(a, b).pvalue:.4f}")
    out = res["패턴모델(선택구간 결정)"].set_index("월")[["예측", "실제", "오차%"]]
    out["기존remainder_오차%"] = base_rem
    out["현행바텀업_오차%"] = base_bu
    out.to_csv(SCRIPTS / "backtest_transport_pattern_model.csv", encoding="utf-8-sig")
    # 패턴 그룹별 기여 오차(검증 구간): 그 그룹 예측오차가 07 지수에 준 영향(%p) 평균절대값
    tp2 = tp.copy()
    tp2["선택"] = tp2["패턴"].map(chosen)
    tp2["pred"] = [r[r["선택"]] for _, r in tp2.iterrows()]
    tp2["기여%p"] = tp2["가중치"] * (tp2["pred"] - tp2["실제"]) / (nf.groupby("월")["가중치"].sum().iloc[0] + 43.2) / 1.0
    g = tp2.groupby(["월", "패턴"])["기여%p"].sum().abs().groupby("패턴").mean()
    print("\n패턴 그룹이 07 지수(포인트 환산 근사)에 준 월평균 |오차| 기여:", g.round(3).to_dict())


if __name__ == "__main__":
    main()
