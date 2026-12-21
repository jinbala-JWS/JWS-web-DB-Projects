"""
2025=100 개편 데이터 재구축 (2026-12-21). 한 번 실행:
  ① 가중치: 2025=100 개편 보도자료(2026-12-18) 붙임2 455개 품목 — weights_2025.csv
  ② 지수: KOSIS DT_1M25001 2000-01~최신
  ③ 출력: ../CPI_Tier_분류.csv(품목·가중치·Tier), cpi_official_monthly_wide.csv, all_tiers_monthly_panel.csv
Tier는 옛 분류(2020=100, tier_2020.csv)를 품목명으로 승계하고, 신규·분할 품목은 NEW_TIER로 지정한다.
사용: python build_base2025.py [끝월 YYYYMM]
"""
import re
import sys
from pathlib import Path

import pandas as pd

from fetch_kosis_cpi import fetch_range, label

SCRIPTS = Path(__file__).resolve().parent
CPI_DIR = SCRIPTS.parent
# 옛 품목에 그대로 대응하는 선행 품목이 있거나 계단식 요금인 신규·분할 품목만 지정, 나머지 신규는 A
NEW_TIER = {"이동수단이용료": ("B", "옛 승용차임차료(B) 승계"), "전기차충전료": ("D", "에너지 요금(2025 개편 신규)")}
norm = lambda x: re.sub(r"[\s,·ㆍ‧∙•・()]+", "", str(x))


def main():
    end = sys.argv[1] if len(sys.argv) > 1 else "202611"
    parts, y = [], 2000
    while y * 100 + 1 <= int(end):
        e = min((y + 4) * 100 + 12, int(end))
        parts.append(fetch_range(f"{y}01", str(e)))
        print(f"  {y}01~{e}: {len(parts[-1])}행", flush=True)
        y += 5
    raw = pd.concat(parts, ignore_index=True)
    raw["월"] = raw["기간"].str[:4] + "-" + raw["기간"].str[4:]
    wide = raw.pivot_table(index="코드", columns="월", values="지수")
    names = raw.drop_duplicates("코드").set_index("코드")["품목명"]
    months = list(wide.columns)

    official = wide.copy()
    official.insert(0, "품목", [label(c, names[c]) for c in wide.index])
    assert not official["품목"].duplicated().any(), "라벨 중복"
    official.to_csv(SCRIPTS / "cpi_official_monthly_wide.csv", index=False, encoding="utf-8-sig")

    w = pd.read_csv(SCRIPTS / "weights_2025.csv", encoding="utf-8-sig")
    weight = dict(zip(w["품목명"].map(norm), w["가중치"]))
    old = pd.read_csv(SCRIPTS / "tier_2020.csv", encoding="utf-8-sig")
    old_tier = {norm(r["품목명"]): (r["Tier"], r["분류근거"], r["세부"]) for _, r in old.iterrows()}
    rows = []
    for code in [c for c in wide.index if len(c) == 6]:
        n = names[code]
        if norm(n) in old_tier:
            tier, why, sub = old_tier[norm(n)]
        else:
            tier, why = NEW_TIER.get(n, ("A", "2025 개편 신규·분할 품목"))
            sub = ""
        rows.append({"품목코드": code, "품목명": n, "가중치": weight[norm(n)], "Tier": tier, "분류근거": why, "세부": sub})
    tiers = pd.DataFrame(rows)
    assert len(tiers) == 455 and abs(tiers["가중치"].sum() - 1000) < 0.05, (len(tiers), tiers["가중치"].sum())
    tiers.to_csv(CPI_DIR / "CPI_Tier_분류.csv", index=False, encoding="utf-8-sig")
    panel = tiers.merge(wide.reset_index().rename(columns={"코드": "품목코드"}), on="품목코드", how="left")
    panel[["품목코드", "품목명", "가중치", "Tier", "분류근거", "세부"] + months].to_csv(
        SCRIPTS / "all_tiers_monthly_panel.csv", index=False, encoding="utf-8-sig")
    # R-ONE 회귀용 CPI 전월비를 새 지수로 다시 계산(R-ONE 값은 그대로)
    rone = pd.read_csv(SCRIPTS / "rone_vs_cpi_monthly.csv", encoding="utf-8-sig")
    for n in ("전세", "월세"):
        s = panel.loc[panel["품목명"] == n].iloc[0]
        chg = pd.Series(s[months].astype(float).values, index=months).pct_change() * 100
        rone[f"CPI_{n}"] = rone["년월"].map(chg)
    rone.to_csv(SCRIPTS / "rone_vs_cpi_monthly.csv", index=False, encoding="utf-8-sig")
    print(f"완료: official {len(official)}행, panel {len(panel)}행, {months[0]}~{months[-1]}, Tier {tiers.Tier.value_counts().to_dict()}")

    # 코드에 품목명이 박혀 있는 목록이 새 바스켓에 모두 있는지 확인
    import forecast_september_2026 as fs
    have = set(tiers["품목명"])
    for tag, group in [("FIXED_SEASON", fs.FIXED_SEASON_NAMES), ("ANNUAL_STEP", fs.ANNUAL_STEP_NAMES),
                       ("SEASONAL_MISC", fs.ANNUAL_SEASONAL_MISC | fs.ANNUAL_SEASONAL_TIER_D),
                       ("OPINET", set(fs.OPINET_REGRESSOR)), ("ANOMALY", set(fs.ANOMALY_MONTHS)), ("RENT", {"전세", "월세"})]:
        miss = sorted(set(group) - have)
        print(f"  {tag}: 없는 품목 {miss}")


if __name__ == "__main__":
    main()
