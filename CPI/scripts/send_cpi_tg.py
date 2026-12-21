"""
CPI 예측 보고를 SSI_AIassist_bot 1:1 채팅으로 보낸다(2026-12-17 사용자 요청).
자격증명은 저장소 밖 ~/.telegram/ (bot_token.txt, alert_chat_id.txt). 값은 읽어서 요청에만 쓰고 출력하지 않는다.
받는 곳은 사용자 1:1 채팅뿐 — 정보방으로는 보내지 않는다.

사용: python send_cpi_tg.py --report ../예측보고/<파일>.md [--dry-run]
      python send_cpi_tg.py --message-file <utf-8 텍스트> [--preview]
      python send_cpi_tg.py --document <파일> [--caption "설명"]
"""
import argparse
import html
import os
import re
import sys
from pathlib import Path

import requests

TG = Path(os.path.expanduser("~")) / ".telegram"
LIMIT = 3800  # sendMessage 4096자 제한


def _inline(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(s, quote=False))


def format_report(md: str) -> str:
    """보고서 md → 텔레그램 HTML. 표는 '▪ 항목: 값 · 값' 줄로 바꾼다."""
    out, header = [], None
    for ln in md.splitlines():
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if header is None:
                header = cells
                out.append(f"<i>({_inline(' · '.join(cells[1:]))})</i>")
            else:
                out.append(f"▪ {_inline(cells[0])}: {_inline(' · '.join(cells[1:]))}")
            continue
        header = None
        if ln.startswith("# "):
            out.append(f"📊 <b>{html.escape(ln[2:], quote=False)}</b>")
        elif ln.startswith("## "):
            out.append(f"<b>{html.escape(ln[3:], quote=False)}</b>")
        elif ln.startswith("- "):
            out.append(f"• {_inline(ln[2:])}")
        else:
            out.append(_inline(ln))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def split(text: str) -> list:
    parts, cur = [], ""
    for line in text.splitlines(keepends=True):
        if cur and len(cur) + len(line) > LIMIT:
            parts.append(cur)
            cur = ""
        cur += line
    return parts + ([cur] if cur.strip() else [])


def send_document(path: str, caption: str = "") -> bool:
    """파일(PDF 등)을 1:1 채팅에 첨부로 보낸다. 예외는 종류만 출력(URL에 토큰)."""
    try:
        token = (TG / "bot_token.txt").read_text(encoding="utf-8").strip()
        chat = (TG / "alert_chat_id.txt").read_text(encoding="utf-8").strip()
        with open(path, "rb") as fh:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendDocument", timeout=120,
                              data={"chat_id": chat, "caption": caption[:1000]},
                              files={"document": (Path(path).name, fh)}).json()
        if not r.get("ok"):
            print(f"telegram send FAILED: {r.get('description')}")
            return False
    except Exception as e:
        print(f"telegram send FAILED: {type(e).__name__}")
        return False
    print(f"telegram 1:1 document ok: {Path(path).name}")
    return True


def send(text: str, preview: bool = False) -> bool:
    """HTML 메시지 발송. 예외 문구에는 토큰이 든 URL이 들어갈 수 있어 종류만 출력한다."""
    try:
        token = (TG / "bot_token.txt").read_text(encoding="utf-8").strip()
        chat = (TG / "alert_chat_id.txt").read_text(encoding="utf-8").strip()
        for part in split(text):
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=30,
                              data={"chat_id": chat, "text": part, "parse_mode": "HTML",
                                    "disable_web_page_preview": "false" if preview else "true"}).json()
            if not r.get("ok"):
                print(f"telegram send FAILED: {r.get('description')}")
                return False
    except Exception as e:
        print(f"telegram send FAILED: {type(e).__name__}")
        return False
    print("telegram 1:1 send ok")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--report")
    g.add_argument("--message-file")
    g.add_argument("--document")
    ap.add_argument("--caption", default="")
    ap.add_argument("--preview", action="store_true", help="링크 미리보기 켜기")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.document:
        sys.exit(0 if send_document(a.document, a.caption) else 1)
    raw = Path(a.report or a.message_file).read_text(encoding="utf-8-sig")
    text = format_report(raw) if a.report else html.escape(raw, quote=False)
    if a.dry_run:
        print(text)
        print(f"--- {len(split(text))} message(s), {len(text)} chars")
        sys.exit(0)
    sys.exit(0 if send(text, a.preview) else 1)
