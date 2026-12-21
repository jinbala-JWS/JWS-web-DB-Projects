"""
CPI 예측 자동 실행: 데이터 갱신 → 예측(현행 하이브리드·패턴모델) → 보고서 → 커밋·푸시.
매월 10·20·28일 예약 작업(cpi-forecast-report)이 이 스크립트를 한 번 실행하고 보고서를 사용자에게 보고한다.

순서: ① git pull(뉴스 점검 루틴이 올린 override 반영) ② 직전월 CPI 실적이 없으면 KOSIS에서 받기(기준개편 감지 시 중단)
③ 대상월 오피넷 MTD 갱신 ④ R-ONE 전세·월세 갱신 ⑤ forecast_monthly 실행 ⑥ 예측보고/ 에 보고서 작성 ⑦ 커밋·푸시
⑧ 텔레그램 1:1 발송(send_cpi_tg.py; 중단·실패 시에는 사유를 보냄). --no-tg로 끈다
이 PC 전용(KOSIS 키가 저장소 밖에 있음). 사용: python run_cpi_forecast.py [--month YYYY-MM] [--stage 20일] [--no-git] [--no-tg]
"""
import argparse
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

import forecast_monthly as fm
import fetch_kosis_cpi as kosis
from item_pattern_model import load_item_overrides
from send_cpi_tg import format_report, send as send_tg

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent.parent
REPORT_DIR = SCRIPTS.parent / "예측보고"
RONE_CSV = SCRIPTS / "rone_vs_cpi_monthly.csv"
OFFICIAL = SCRIPTS / "cpi_official_monthly_wide.csv"
PANEL = SCRIPTS / "all_tiers_monthly_panel.csv"


class Abort(RuntimeError):
    pass


def git(*args, check=False):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)} 실패: {r.stderr.strip()[-300:]}")
    return r


def read_wide():
    df = pd.read_csv(OFFICIAL, encoding="utf-8-sig")
    ic = df.columns[0]
    return df.drop_duplicates(subset=ic, keep="first").set_index(ic)


def months_of(df):
    return sorted(c for c in df.columns if c[:2] in ("19", "20"))


def update_actuals(prev: str, notes: list):
    """직전월 CPI 실적이 패널에 없으면 KOSIS에서 받아 붙인다. 지수 기준이 바뀌었으면 아무것도 쓰지 않고 중단."""
    off = read_wide()
    last = months_of(off)[-1]
    while last < prev:
        month = fm.shift_month(last, 1)
        try:
            check = kosis.fetch_month(last.replace("-", ""))
        except RuntimeError as e:
            if "통계표가 존재하지" not in str(e):
                raise
            raise Abort("KOSIS의 옛 통계표(DT_1J22001, 2020=100)가 삭제됐습니다. 2025=100 새 표(DT_1M25001)로 패널·가중치를 "
                        "다시 만들어야 예측할 수 있습니다(CPI/2025기준_개편내용.md).")
        kosis_total = float(check.loc[check["코드"] == "0", "지수"].iloc[0])
        stored = float(off.loc["0 총지수", last])
        if abs(kosis_total - stored) > 0.011:
            raise Abort(f"KOSIS의 {last} 총지수 {kosis_total}가 저장값 {stored}와 다릅니다. 2025=100 기준개편(2026-12-18 공표)로 "
                        "지수 체계가 바뀐 것으로 보입니다. 패널(가중치·품목)을 새 기준으로 다시 만들기 전에는 예측할 수 없습니다.")
        df = kosis.fetch_month(month.replace("-", ""))
        backup = {p: p.read_bytes() for p in (OFFICIAL, PANEL)}
        df.to_csv(SCRIPTS / f"kosis_cpi_{month.replace('-', '')}.csv", index=False, encoding="utf-8-sig")
        kosis.update_panels(df, month.replace("-", ""))
        for p in (OFFICIAL, PANEL):
            d = pd.read_csv(p, encoding="utf-8-sig")
            if d[month].isna().sum() > d[last].isna().sum():
                for q, b in backup.items():
                    q.write_bytes(b)
                raise Abort(f"{month} 실적에 미매칭 품목이 늘었습니다({p.name}). 품목 체계 변경으로 보고 되돌렸습니다.")
        notes.append(f"KOSIS에서 {month} 실적 추가")
        off = read_wide()
        last = month


def update_opinet(target: str, notes: list):
    r = subprocess.run([sys.executable, str(SCRIPTS / "append_opinet_mtd.py"), target], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    if r.returncode:
        notes.append(f"⚠ 오피넷 MTD 갱신 실패: {(r.stderr.strip().splitlines() or ['?'])[-1]}")
        return "갱신 실패"
    return next((x for x in lines if "MTD:" in x), lines[0] if lines else "?")


def update_rone(prev: str, notes: list):
    """R-ONE 월간 전세·월세 전월비(전국 주택종합)를 rone_vs_cpi_monthly.csv에 새 달만 덧붙인다."""
    try:
        res = requests.post(
            "https://www.reb.or.kr/r-one/portal/stat/chgRate/searchRegionChartData.do",
            data={"itmId": "1000010", "chartDtaDiv": "R1", "hdnChgType": "01", "startDate": "",
                  "wrttimeIdtfrId": prev.replace("-", ""), "dtacycleCd": "MM"},
            headers={"User-Agent": "Mozilla/5.0",
                     "Referer": "https://www.reb.or.kr/r-one/portal/stat/chgRate/tradeChgStatsPage.do"},
            timeout=60).json()["result"]
    except Exception as e:  # 실패해도 예측은 잠정치로 계속
        notes.append(f"⚠ R-ONE 조회 실패({type(e).__name__}) — 잠정치 사용")
        return
    vals = {}
    for x in res:
        if x["BLD_GB"] in ("02", "03"):
            m = str(x["wrttimeIdtfrId"])
            vals.setdefault(f"{m[:4]}-{m[4:]}", {})[x["BLD_GB"]] = float(x["dataVal"])
    have = pd.read_csv(RONE_CSV, encoding="utf-8-sig")
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    name_col = panel.columns[1]
    cols = months_of(panel)
    add = []
    for m in sorted(vals):
        if m <= have["년월"].iloc[-1] or m > prev or m not in cols or set(vals[m]) != {"02", "03"}:
            continue
        pct = {}
        for n in ("전세", "월세"):
            s = panel.loc[panel[name_col] == n].iloc[0]
            pct[n] = (float(s[m]) / float(s[fm.shift_month(m, -1)]) - 1) * 100
        add.append({"년월": m, "RONE_전세": vals[m]["02"], "RONE_월세": vals[m]["03"], "CPI_전세": pct["전세"], "CPI_월세": pct["월세"]})
    if add:
        pd.concat([have, pd.DataFrame(add)], ignore_index=True).to_csv(RONE_CSV, index=False, encoding="utf-8-sig")
        notes.append("R-ONE 추가: " + ", ".join(f"{a['년월']} 전세 {a['RONE_전세']}%/월세 {a['RONE_월세']}%" for a in add))


def pct(a, b):
    return (a / b - 1) * 100


def write_report(res, stage, opinet_line, notes, previous):
    t, p = res["target"], res["prev_total"]
    h, m, ago = res["hybrid_total"], res["pattern_total"], res["ago_total"]
    L = [f"# {t} CPI 예측 — {stage} ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"**공식(현행 하이브리드) 전월비 {pct(h, p):+.2f}% · 전년비 {pct(h, ago):+.2f}% · 지수 {h:.2f}**", "",
         f"직전월({res['prev']}) 실제 {p:.2f}. 패턴모델은 병행 기록(그림자)이며 공식이 아니다.", "",
         "| 방식 | 지수 | 전월비 | 전년비 |" + (" 직전 회차 대비 |" if previous is not None else ""),
         "|---|---:|---:|---:|" + ("---:|" if previous is not None else "")]
    for name, v, col in [("현행 하이브리드", h, "현행하이브리드"), ("패턴모델", m, "패턴모델")]:
        row = f"| {name} | {v:.3f} | {pct(v, p):+.3f}% | {pct(v, ago):+.2f}% |"
        if previous is not None:
            row += f" {v - float(previous[col]):+.3f} |"
        L.append(row)
    if previous is not None:
        L += ["", f"직전 회차: {previous['회차']} ({previous['실행일시']})."]
    c = res["table"]
    L += ["", "## 대분류별 전월비", "", "| 대분류 | 현행 하이브리드 | 패턴모델 |", "|---|---:|---:|"]
    for k, r in c.iterrows():
        L.append(f"| {k} | {pct(r['현행하이브리드'], r['직전 실제']):+.2f}% | {pct(r['패턴모델'], r['직전 실제']):+.2f}% |")
    ov = load_item_overrides(t)
    bt = pd.read_csv(SCRIPTS / "all_tiers_forecast_vs_actual.csv", nrows=1)
    bt_last = max(x[5:] for x in bt.columns if x.startswith("pred_"))
    L += ["", "## 반영한 데이터", "",
          f"- 오피넷: {opinet_line}"]
    for n, mm in res["rone_memo"].items():
        L.append(f"- R-ONE {n}: {mm['R-ONE입력%']:.2f}% ({mm['근거']}) → {n} 전월비 {mm['예측전월비%']:+.3f}%")
    L.append("- 뉴스 override: " + (", ".join(f"{k} {v:+.1f}%" for k, v in ov.items()) if ov else "이번 대상월 해당 없음"))
    L.append(f"- 하이브리드 편향보정의 오차 표본은 {bt_last}까지다(이후 갱신 안 됨).")
    L += [f"- {x}" for x in notes]
    log = pd.read_csv(fm.SHADOW_LOG, encoding="utf-8-sig")
    done = log[(log["대상월"] == res["prev"]) & log["실제"].notna()]
    if len(done):
        L += ["", f"## 지난달({res['prev']}) 실적 대비", "", "| 회차 | 현행 오차 | 패턴 오차 |", "|---|---:|---:|"]
        L += [f"| {r['회차']} | {r['현행오차%']:+.3f}% | {r['패턴오차%']:+.3f}% |" for _, r in done.iterrows()]
    if t == "2026-12":
        L += ["", "## 주의: 2025=100 기준개편",
              "2026-12-18 개편 결과 공표, 12월 실적(12/31)부터 새 기준으로 발표된다. 위 지수는 2020=100 값이므로 "
              "**실적과는 지수 수준이 아니라 전월비·전년비로 비교**해야 한다. 가중치·품목이 바뀌어 전년비는 소급 개정의 영향도 받는다. "
              "2027년 1월 회차부터는 새 기준으로 패널을 다시 만들기 전까지 자동 예측이 중단된다."]
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / f"{t}_{stage}_{date.today():%m%d}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def stop(a, message: str) -> int:
    print(f"중단: {message}")
    if not a.no_tg:
        send_tg(format_report(f"# CPI 예측 중단\n\n{message}\n\n예측치를 내지 않았습니다."))
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--no-tg", action="store_true")
    a = ap.parse_args()
    try:
        return run(a)
    except Exception as e:
        stop(a, f"스크립트 실패 — {type(e).__name__}: {str(e)[:300]}")
        raise


def run(a):
    today = date.today()
    target = a.month or f"{today:%Y-%m}"
    stage = a.stage or ("상반월" if today.day <= 14 else "20일" if today.day <= 24 else "월말확정")
    notes = []
    fm.lower_priority()
    if not a.no_git:
        r = git("pull", "--no-rebase", "--no-edit", "-q")
        if r.returncode:
            notes.append(f"⚠ git pull 실패 — 뉴스 루틴의 최신 override가 빠졌을 수 있음: {r.stderr.strip()[-200:]}")
    try:
        update_actuals(fm.shift_month(target, -1), notes)
    except Abort as e:
        return stop(a, str(e))
    except Exception as e:
        return stop(a, f"{fm.shift_month(target, -1)} CPI 실적을 받지 못했습니다 — {type(e).__name__}: {str(e)[:300]}")
    if target in months_of(read_wide()):
        return stop(a, f"{target} 실적이 이미 발표돼 있습니다. --month로 다음 달을 지정하세요.")
    opinet_line = update_opinet(target, notes)
    update_rone(fm.shift_month(target, -1), notes)

    previous = None
    if fm.SHADOW_LOG.exists():
        lg = pd.read_csv(fm.SHADOW_LOG, encoding="utf-8-sig")
        same = lg[lg["대상월"] == target]
        previous = same.iloc[-1] if len(same) else None
    res = fm.run_stage(argparse.Namespace(month=target, stage=stage, rone="", no_log=False))
    fm.evaluate()
    path = write_report(res, stage, opinet_line, notes, previous)

    if not a.no_git:
        files = [path, fm.SHADOW_LOG, RONE_CSV, OFFICIAL, PANEL,
                 SCRIPTS / "raw_opinet_gasoline_diesel_kerosene.tsv", SCRIPTS / "raw_opinet_auto_lpg.tsv",
                 SCRIPTS / f"forecast_{target}_bottomup_items.csv", SCRIPTS / f"forecast_{target}_pattern_items.csv",
                 *SCRIPTS.glob("kosis_cpi_*.csv")]
        try:
            git("add", "--", *[str(f) for f in files if f.exists()], check=True)
            git("commit", "-q", "-m", f"CPI 예측 자동보고: {target} {stage}\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>", check=True)
            git("push", "-q", "origin", "HEAD", check=True)
            print("커밋·푸시 완료")
        except RuntimeError as e:
            print(f"⚠ {e}")
    print(f"\n===== 보고서: {path} =====")
    print(path.read_text(encoding="utf-8"))
    if not a.no_tg:
        send_tg(format_report(path.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
