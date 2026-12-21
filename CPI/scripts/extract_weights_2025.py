"""보도자료 붙임2(22~27쪽)에서 2025년 기준 품목별 가중치를 뽑아 KOSIS DT_1M25001 코드와 맞춘다."""
import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf
import requests

HERE = Path(__file__).resolve().parent
KEY = Path(r"C:\Users\infomax\Documents\DB for Claude\.credentials\kosis_api_key.txt").read_text(encoding="utf-8").strip()
LINE = re.compile(r"^(.*?)\s*(\d{1,3}\.\d)\s+([ⓐ-ⓩ])")
norm = lambda x: re.sub(r"[\s,·ㆍ‧∙•・()]+", "", str(x))

doc = pymupdf.open(sys.argv[1])
found, odd = [], []
for pno in range(21, 27):
    for tb in doc[pno].find_tables().tables:
        for row in tb.extract():
            for cell in row:
                if not cell:
                    continue
                for ln in cell.split("\n"):
                    m = LINE.match(ln.strip())
                    if m and m.group(1):
                        found.append((m.group(1).strip(), float(m.group(2)), pno + 1))
                    elif re.search(r"\d\.\d", ln):
                        odd.append((pno + 1, ln))
w = pd.DataFrame(found, columns=["품목명", "가중치", "쪽"])
print("추출", len(w), "합계", round(w["가중치"].sum(), 1), "해석 못한 줄", len(odd), odd[:10])

r = requests.get("https://kosis.kr/openapi/Param/statisticsParameterData.do", timeout=120, params=dict(
    method="getList", apiKey=KEY, format="json", jsonVD="Y", prdSe="M", orgId="101", tblId="DT_1M25001",
    itmId="ALL", objL1="T10", objL2="ALL", startPrdDe="202611", endPrdDe="202611"))
r.encoding = "utf-8"
k = pd.DataFrame(r.json())[["C2", "C2_NM"]]
leaf = k[k.C2.str.len() == 6].copy()
leaf["key"] = leaf.C2_NM.map(norm)
w["key"] = w["품목명"].map(norm)
print("KOSIS 품목", len(leaf), "KOSIS 이름중복", leaf.key.duplicated().sum(), "PDF 이름중복", w.key.duplicated().sum())
m = leaf.merge(w, on="key", how="outer", indicator=True)
for side, col in (("left_only", "C2_NM"), ("right_only", "품목명")):
    x = m[m._merge == side]
    print(side, len(x), list(zip(x[col], x["C2"] if side == "left_only" else x["가중치"])))
ok = m[m._merge == "both"].sort_values("C2")
ok = ok.assign(대분류=ok.C2.str[0])
print(ok.groupby("대분류")["가중치"].agg(["count", "sum"]).round(1).to_string())
w.to_csv(HERE / "weights_2025.csv", index=False, encoding="utf-8-sig")
