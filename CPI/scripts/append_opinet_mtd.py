"""
일별 수집 로그(daily_price_log.csv, 오피넷_기준일 기준)에서 지정월의 MTD(월초~현재) 평균을
계산해 raw_opinet_gasoline_diesel_kerosene.tsv / raw_opinet_auto_lpg.tsv에 해당 월 행으로
넣는다(이미 그 월 행이 있으면 교체 - 재실행해도 안전). 월중 예측(상반월 등)에서 오피넷
회귀변수의 '당월 실측' 값으로 쓰인다.

2026-12-02부터 **휘발유·경유 월평균은 네이버 증권(OIL_GSL/OIL_LO, 출처=오피넷, 인증키 불필요)**
일별 시계열에서 가져온다(일별 수집 로그가 멈춰도 영향 없음, 2008-04~ 전체 이력 제공, 오피넷
월평균과 차이 평균 0.15원 — 데이터_관리대장.md 참조). 네이버에 없는 등유·자동차용LPG는 기존대로
daily_price_log.csv에서 계산한다. 네이버 조회 실패 시 휘발유·경유도 로그로 대체한다.

사용: python append_opinet_mtd.py 2026-12            (그 달 행 전체 갱신)
      python append_opinet_mtd.py 2026-11 --fuel-only (기존 행의 휘발유·경유만 네이버 월평균으로 교체,
                                                       등유·LPG와 다른 열은 보존 — 부분월 행 백필용)
"""
import re
import sys
from pathlib import Path

import pandas as pd
import requests

SCRIPTS = Path(__file__).resolve().parent
LOG = SCRIPTS.parent / "일별가격추적" / "daily_price_log.csv"


def mtd(month: str):
    y, m = month.split("-")
    df = pd.read_csv(LOG, encoding="utf-8-sig")
    df.columns = ["수집일자", "오피넷기준일", "고급휘발유", "보통휘발유", "자동차용경유", "실내등유", "자동차용LPG", "원달러환율"]
    sel = df[df["오피넷기준일"].str.contains(f"{y}년{m}월", na=False)].copy()
    if sel.empty:
        raise LookupError(f"{month} 일별 데이터 없음")
    days = pd.to_datetime(sel["오피넷기준일"].str.extract(r"(\d{4})년(\d{2})월(\d{2})일").agg("-".join, axis=1))
    return sel, days.min().strftime("%m/%d"), days.max().strftime("%m/%d")


NAVER_CODE = {"보통휘발유": "OIL_GSL", "자동차용경유": "OIL_LO"}
NAVER_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://stock.naver.com/"}


def naver_month_mean(code: str, month: str):
    """네이버 일별 시계열(최신순 페이지)에서 month(YYYY-MM)의 일별 평균. (평균, 일수, 첫날, 마지막날)."""
    rows, page = [], 1
    while True:
        r = requests.get(f"https://api.stock.naver.com/marketindex/energy/{code}/prices?page={page}&pageSize=40",
                         headers=NAVER_HEADERS, timeout=20).json()
        if not r:
            break
        rows += r
        if r[-1]["localTradedAt"][:7] < month:  # 목표월보다 과거까지 내려왔으면 충분
            break
        page += 1
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["localTradedAt"].str[:10])
    df["price"] = df["closePrice"].str.replace(",", "").astype(float)
    sel = df[df["date"].dt.strftime("%Y-%m") == month].drop_duplicates("date")
    if sel.empty:
        raise ValueError(f"네이버 {code} {month} 데이터 없음")
    return sel["price"].mean(), len(sel), sel["date"].min().strftime("%m/%d"), sel["date"].max().strftime("%m/%d")


def replace_row(path: Path, key_regex: str, new_line: str):
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = [l for l in lines if not re.match(key_regex, l)]
    lines.append(new_line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fuel_only = "--fuel-only" in sys.argv
    month = args[0] if args else None
    if not month:
        raise SystemExit("사용: python append_opinet_mtd.py YYYY-MM [--fuel-only]")
    y, m = month.split("-")
    gd_path = SCRIPTS / "raw_opinet_gasoline_diesel_kerosene.tsv"

    try:
        g, ng, g0, g1 = naver_month_mean(NAVER_CODE["보통휘발유"], month)
        d, nd, _, _ = naver_month_mean(NAVER_CODE["자동차용경유"], month)
        src = f"네이버 OIL_GSL/OIL_LO {g0}~{g1} 일별평균 {ng}일"
        fuel_ok = True
    except Exception as e:  # 네이버 장애 시 로그로 대체
        print(f"[경고] 네이버 조회 실패({e}) -> daily_price_log.csv로 대체")
        fuel_ok = False

    if fuel_only:
        if not fuel_ok:
            raise SystemExit("--fuel-only는 네이버 조회가 필요함")
        line = next((l for l in gd_path.read_text(encoding="utf-8").splitlines() if re.match(rf"^{y}년{m}월", l)), None)
        if line is None:
            raise SystemExit(f"{month} 기존 행이 없음 - --fuel-only 없이 실행")
        cells = line.split("	")
        label = f"{cells[0].split(chr(40))[0]}(휘발유·경유 {src}; 등유 기존값)"
        cells[0], cells[2], cells[3] = label, f"{g:.2f}", f"{d:.2f}"
        replace_row(gd_path, rf"^{y}년{m}월", "	".join(cells))
        print(f"{month} 휘발유 {g:.2f} 경유 {d:.2f} (네이버 {ng}일) - 기존 행 보존 갱신")
        return

    try:
        sel, d0, d1 = mtd(month)
    except LookupError:  # 일별 수집이 멈춘 달: 네이버 휘발유·경유만 기록하고 등유·LPG는 비워 둔다(회귀는 드리프트 폴백)
        if not fuel_ok:
            raise SystemExit(f"{month}: 네이버도 로그도 데이터 없음")
        replace_row(gd_path, rf"^{y}년{m}월",
                    f"{y}년{m}월(부분월,휘발유·경유 {src}; 등유·LPG 일별로그 없음)	-	{g:.2f}	{d:.2f}	-	-")
        print(f"{month}: 휘발유 {g:.2f} 경유 {d:.2f} ({src}) | 등유·LPG는 일별 로그에 해당 월 데이터가 없어 기록 안 함")
        return
    n = len(sel)
    gl, dl, k, lpg = (sel[c].astype(float).mean() for c in ["보통휘발유", "자동차용경유", "실내등유", "자동차용LPG"])
    if not fuel_ok:
        g, d, src = gl, dl, f"daily_price_log.csv {d0}~{d1} 일별평균 {n}일"

    replace_row(gd_path, rf"^{y}년{m}월",
                f"{y}년{m}월(부분월,휘발유·경유 {src}; 등유 daily_price_log {d0}~{d1} {n}일)	-	{g:.2f}	{d:.2f}	{k:.2f}	-")
    replace_row(SCRIPTS / "raw_opinet_auto_lpg.tsv", rf"^{y}-{m}",
                f"{y}-{m}(부분월,{d0}~{d1} {n}일평균,daily_price_log.csv 기준)	{lpg:.2f}")
    print(f"{month} MTD: 휘발유 {g:.2f} 경유 {d:.2f} ({src}) | 등유 {k:.2f} 자동차용LPG {lpg:.2f} (로그 {d0}~{d1}, {n}일)")


if __name__ == "__main__":
    main()
