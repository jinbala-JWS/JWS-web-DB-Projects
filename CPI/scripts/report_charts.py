"""보고자료용 차트(PNG)와 대분류 표를 병행 로그의 최신 예측에서 만든다.

사용: python report_charts.py [대상월]   → ../예측보고/<대상월>_charts.png, 대분류 표(md)는 표준출력
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from fetch_kosis_cpi import MAJOR
from hybrid_category_model import category_weights

SCRIPTS = Path(__file__).resolve().parent
BLUE, RED, INK, MUTED, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e7e7e7"


def main():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    log = pd.read_csv(SCRIPTS / "shadow_log_pattern_vs_hybrid.csv", encoding="utf-8-sig")
    log = log[log["기준"] == "2025=100"]
    target = sys.argv[1] if len(sys.argv) > 1 else log["대상월"].iloc[-1]
    row = log[log["대상월"] == target].iloc[-1]
    off = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig").set_index("품목")
    months = list(off.columns)
    prev = months[-1]
    total = off.loc["0 총지수"].astype(float)
    ago = f"{int(target[:4]) - 1}{target[4:]}"

    shown = months[-12:] + [target]
    series = pd.concat([total, pd.Series({target: float(row["현행하이브리드"])})])
    mom = series.pct_change() * 100
    yoy = series.pct_change(12) * 100

    w = category_weights()
    cats = list(MAJOR.values())
    fc = pd.Series({c: float(row[f"{c}|현행"]) for c in cats})
    pv = off.loc[cats, prev].astype(float)
    ctb = w[cats] / 1000 * (fc - pv) / float(total[prev]) * 100

    fig = plt.figure(figsize=(7.6, 6.0), dpi=200)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.45, wspace=0.62)
    labels = [f"{m[2:4]}.{int(m[5:])}" for m in shown]
    for k, (data, title) in enumerate([(mom, "전월비 (%)"), (yoy, "전년동월비 (%)")]):
        ax = fig.add_subplot(grid[k, 0])
        vals = [float(data[m]) for m in shown]
        if k == 0:
            bars = ax.bar(range(len(vals)), vals, width=0.68, color=BLUE)
            bars[-1].set_facecolor("white")
            bars[-1].set_edgecolor(BLUE)
            bars[-1].set_hatch("////")
        else:
            ax.plot(range(len(vals) - 1), vals[:-1], color=BLUE, lw=2)
            ax.plot(range(len(vals) - 2, len(vals)), vals[-2:], color=BLUE, lw=2, ls=(0, (2, 1.5)))
            ax.plot(len(vals) - 1, vals[-1], "o", ms=6, mfc="white", mec=BLUE, mew=2)
            ax.set_ylim(min(vals) - 0.4, max(vals) + 0.5)
        ax.annotate(f"전망\n{vals[-1]:+.2f}" if k == 0 else f"전망\n{vals[-1]:.2f}", (len(vals) - 1, vals[-1]),
                    xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(-0.6, len(vals) + 1.4)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xticks(range(0, len(vals), 3), labels[::3])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)

    ax = fig.add_subplot(grid[:, 1])
    s = ctb.sort_values()
    ax.barh(range(len(s)), s.values, height=0.66, color=[BLUE if v >= 0 else RED for v in s.values])
    ax.set_yticks(range(len(s)), [c[3:] for c in s.index], fontsize=8.5, color=INK)
    for i, v in enumerate(s.values):
        ax.annotate(f"{v:+.3f}", (v, i), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    ax.set_xlim(min(s.min(), 0) - 0.04, s.max() * 1.25)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(f"{int(target[5:])}월 전월비 대분류 기여도 (%p)", loc="left", fontsize=10, color=INK)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(length=0)

    out = SCRIPTS.parent / "예측보고" / f"{target}_charts.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(out)

    yo = off.loc[cats, ago].astype(float)
    print("| 대분류 | 가중치 | 11월 전월비 | 12월 전월비 전망 | 12월 전년비 전망 | 기여도(%p) |")
    print("|---|---:|---:|---:|---:|---:|")
    before = off.loc[cats, months[-2]].astype(float)
    for c in cats:
        print(f"| {c} | {w[c]:.1f} | {(pv[c] / before[c] - 1) * 100:+.2f}% | {(fc[c] / pv[c] - 1) * 100:+.2f}% "
              f"| {(fc[c] / yo[c] - 1) * 100:+.2f}% | {ctb[c]:+.3f} |")
    print(f"| 총지수 | 1000.0 | {float(mom[prev]):+.2f}% | {float(mom[target]):+.2f}% | {float(yoy[target]):+.2f}% | {ctb.sum():+.3f} |")


if __name__ == "__main__":
    main()
