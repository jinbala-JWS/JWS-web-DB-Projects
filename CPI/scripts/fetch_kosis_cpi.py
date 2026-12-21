"""
KOSIS OpenAPI로 지출목적별 소비자물가지수(품목포함, 2025=100, DT_1M25001) 전국 전 항목
(총지수+대분류12+중분류39+소분류70+품목455=577개)을 받아 학습 패널에 붙인다.
(2020=100 옛 표 DT_1J22001은 2026-12 개편 때 삭제됐다. 2025=100 전환은 build_base2025.py)

사용: python fetch_kosis_cpi.py 202612 [202701 ...]
인증키는 저장소 밖 로컬 파일에서 읽는다(git에 올리지 않음).
패널 매칭은 품목코드 기준(개편 전에는 이름 매칭이었다).
"""
import sys
from pathlib import Path

import pandas as pd
import requests

KEY_PATH = Path(r"C:\Users\infomax\Documents\DB for Claude\.credentials\kosis_api_key.txt")
SCRIPTS = Path(__file__).resolve().parent
URL = "https://kosis.kr/openapi/Param/statisticsParameterData.do"
TABLE = "DT_1M25001"
MAJOR = {"A": "01 식료품 및 비주류음료", "B": "02 주류 및 담배", "C": "03 의류 및 신발", "D": "04 주택, 수도, 전기 및 연료",
         "E": "05 가정용품 및 가사 서비스", "F": "06 보건", "G": "07 교통", "H": "08 정보통신", "I": "09 오락 및 문화",
         "J": "10 교육", "K": "11 음식 및 숙박", "L": "12 기타 상품 및 서비스"}


def label(code: str, name: str) -> str:
    """cpi_official_monthly_wide.csv의 '품목' 열 표기."""
    if code == "0":
        return "0 총지수"
    if len(code) == 1:
        return MAJOR[code]
    nn = MAJOR[code[0]][:2]
    if len(code) == 3:
        return f"{nn}.{int(code[1:3])} {name}"
    if len(code) == 4:
        return f"{nn}.{int(code[1:3])}.{code[3]} {name}"
    return name


def fetch_range(start: str, end: str) -> pd.DataFrame:
    """start~end(YYYYMM) 전 항목 긴 형식: [코드, 품목명, 기간, 지수, KOSIS갱신일, 레벨]."""
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    params = dict(method="getList", apiKey=key, itmId="ALL", objL1="T10", objL2="ALL", format="json", jsonVD="Y",
                  prdSe="M", startPrdDe=start, endPrdDe=end, orgId="101", tblId=TABLE)
    r = requests.get(URL, params=params, timeout=300)
    r.encoding = "utf-8"
    data = r.json()
    if isinstance(data, dict) and "err" in data:
        raise RuntimeError(f"KOSIS API 오류: {data}")
    df = pd.DataFrame(data)[["C2", "C2_NM", "PRD_DE", "DT", "LST_CHN_DE"]]
    df.columns = ["코드", "품목명", "기간", "지수", "KOSIS갱신일"]
    df["지수"] = pd.to_numeric(df["지수"], errors="coerce")
    df["레벨"] = df["코드"].map(lambda c: 0 if c == "0" else {1: 1, 3: 2, 4: 3}.get(len(c), 4))
    return df


def fetch_month(yyyymm: str) -> pd.DataFrame:
    return fetch_range(yyyymm, yyyymm)


def update_panels(months_df: pd.DataFrame, yyyymm: str):
    col = f"{yyyymm[:4]}-{yyyymm[4:]}"
    by_code = dict(zip(months_df["코드"], months_df["지수"]))
    by_label = {label(c, n): v for c, n, v in zip(months_df["코드"], months_df["품목명"], months_df["지수"])}
    for fname, key, mapping in [("cpi_official_monthly_wide.csv", "품목", by_label),
                                ("all_tiers_monthly_panel.csv", "품목코드", by_code)]:
        path = SCRIPTS / fname
        df = pd.read_csv(path, encoding="utf-8-sig")
        df[col] = df[key].map(mapping)
        n_missing = int(df[col].isna().sum())
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"[{fname}] {len(df)}행, {col} 미매칭 {n_missing}행")


def main():
    for m in sys.argv[1:]:
        df = fetch_month(m)
        out = SCRIPTS / f"kosis2025_cpi_{m}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{m}: {len(df)}개 항목 저장 -> {out.name} (총지수 {df.loc[df['코드']=='0','지수'].iloc[0]})")
        update_panels(df, m)


if __name__ == "__main__":
    main()
