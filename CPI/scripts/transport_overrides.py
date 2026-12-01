"""
07 교통 "특별 이슈" 반영 — 택시·버스·지하철·열차·고속도로 요금 인상 등 뉴스로 확인된 이벤트를
교통_요금개정_override.csv에서 읽어, 그 달에만 해당 품목을 remainder 탑다운에서 빼서
"직전월 공식지수 × (1+CPI품목변동률%/100)"로 고정하는 데 쓴다(residual_topdown의 extra_pulled).

CSV 열: 품목명, 적용월(YYYY-MM), CPI품목변동률%, 근거
- 품목명은 07 교통 세부품목(시내버스료·시외버스료·택시료·도시철도료·열차료·도로통행료·
  국내항공료·국제항공료·주차료 등).
- **CPI품목변동률%는 서울 등 한 지역의 요금 인상률이 아니라 "전국 CPI 품목지수가 그 달 얼마나
  오를지"의 추정치**다. 지자체별 시행 시점이 분산되므로(뉴스기반_요금개정이력.md §5: 서울
  2023-04 버스 인상이 CPI엔 2023-08·10에 걸쳐 반영) 지역 가중치·시행일을 감안해 직접 환산해 적는다.
- 적용월 한 달에만 적용된다(다음 달부터는 그 인상이 이미 히스토리에 들어 있어 평소처럼 remainder).
- 이벤트가 없으면 CSV는 비어 있고 평소 remainder 탑다운이 그대로 돈다.
"""
import pandas as pd
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
OVERRIDE_CSV = SCRIPTS / "교통_요금개정_override.csv"
TRANSPORT_PREFIX = "G"  # 품목코드 첫 글자(07 교통)


def transport_weights() -> dict:
    tier = pd.read_csv(SCRIPTS.parent / "CPI_Tier_분류.csv", encoding="utf-8-sig")
    tier.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"]
    t = tier[tier["품목코드"].str.startswith(TRANSPORT_PREFIX)]
    return dict(zip(t["품목명"], t["가중치"]))


def load_overrides(target: str, prev_actual: dict, already_pulled=("휘발유", "경유", "자동차용LPG")) -> dict:
    """target(YYYY-MM)에 적용되는 이벤트 -> {품목명: (가중치, 예측치)}.
    prev_actual: {품목명: 직전월 공식지수}. 이미 실측기반으로 빼는 연료 품목은 무시한다."""
    if not OVERRIDE_CSV.exists():
        return {}
    df = pd.read_csv(OVERRIDE_CSV, encoding="utf-8-sig")
    df = df[df["적용월"].astype(str) == target]
    w = transport_weights()
    out = {}
    for _, r in df.iterrows():
        name = r["품목명"]
        if name in already_pulled:
            continue
        if name not in w:
            raise ValueError(f"교통_요금개정_override.csv: '{name}'는 07 교통 세부품목이 아님")
        out[name] = (w[name], float(prev_actual[name]) * (1 + float(r["CPI품목변동률%"]) / 100))
    return out
