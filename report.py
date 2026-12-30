"""用 Matplotlib 繪圖，將算好的資料填入離線 HTML 範本。"""
import base64
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

INK, ACCENT, SOFT, GRID = "#152532", "#ce431c", "#556773", "#d9e0e3"
PLOTS = ["points", "errors", "residuals", "correlations"]


def draw_plots(data, out):
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
                         "ytick.color": INK, "font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.bottom": False, "axes.spines.left": False})
    # 原簡報第 25 頁。依實際排名連線以利逐位對照，橫軸不代表時間。
    df = data["predictions"].sort_values("official_rank")
    red, teal = "#c43a27", "#127970"
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.vlines(x, df.actual, df.B, color="#bcc7ce", lw=1.25, linestyles=":")
    ax.plot(x, df.actual, color=red, marker="o", markersize=6, lw=2, label="Actual")
    ax.plot(x, df.B, color=teal, marker="D", markersize=5, lw=2, label="Predicted")
    ax.set_xticks(x, df.surname, rotation=42, ha="right", rotation_mode="anchor", fontsize=10)
    ax.set(xlim=(-.4, len(x)-.55), ylim=(-8, 462), ylabel="Championship points")
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=12)
    save(fig, out, "points", "2025  /  Driver points by final standing",
         f"Model B   ·   2022–2024 history   ·   {len(df)} opening-round drivers ranked by actual points",
         top=.79, left=.085, bottom=.21)

    ordered = df.sort_values("resid_B")
    r = ordered.resid_B
    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.axvline(0, color=INK, lw=1)
    ax.barh(x, r, height=.57, color=[red if v>=0 else teal for v in r])
    for y, v in enumerate(r):
        ax.text(v+(3 if v>=0 else -3), y, f"{v:+.1f}", va="center",
                ha="left" if v>=0 else "right", fontsize=10)
    ax.set_yticks(x, ordered.surname)
    ax.set(xlim=(min(r.min(), 0)-39, max(r.max(), 0)+39), ylim=(-.7, len(df)-.3),
           xlabel="Actual minus predicted points")
    ax.tick_params(length=0, pad=7)
    save(fig, out, "errors", "2025  /  Prediction error by driver",
         "Model B   ·   Red, positive: underestimated   /   Teal, negative: overestimated",
         top=.82, left=.16)

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)
    bound = max(50, np.ceil(df[["resid_" + m for m in "ABC"]].abs().max().max() / 50) * 50)
    bins = np.arange(-bound, bound + 1, 50)
    for ax, model in zip(axes, "ABC"):
        r = df["resid_" + model]
        heights, _, _ = ax.hist(r, bins=bins, color=INK, edgecolor="white", rwidth=.96)
        ax.axvline(0, color=ACCENT, lw=1.7)
        for x, n in zip(bins[:-1] + 25, heights):
            if n:
                ax.text(x, n + .18, str(int(n)), ha="center", size=10)
        ax.set_title(f"Model {model}    /    MAE {r.abs().mean():.2f}", loc="left", pad=12, fontsize=12)
        ax.set_xticks(np.arange(-bound, bound + 1, 100 if bound <= 200 else 200))
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Number of drivers")
    axes[0].set_ylim(0, max(ax.get_ylim()[1] for ax in axes) + 1)
    axes[0].yaxis.get_major_locator().set_params(integer=True)
    save(fig, out, "residuals", "2025  /  Residual distribution",
         "Actual minus predicted points   ·   Positive values indicate underprediction   ·   Bin width 50 points",
         top=.69, bottom=.12)

    summary = data["summary"].set_index("term")
    corr = summary.pearson_r.drop("actual").sort_values()
    names = {"prev_points":"Previous points", "qual_mean":"Qualifying rank", "lap_mean":"Fastest-lap rank",
             "age":"Age", "age_sq":"Age squared", "grid":"Starting grid position",
             "fastestLapSpeed":"Fastest-lap speed", "avg_constructor_points":"Team points per seat",
             "avg_pit_duration":"Pit duration",
             "dnf_rate":"Retirement rate",
             "finish_sd":"Finish rank SD", "no_history":"No previous record"}
    fig, ax = plt.subplots(figsize=(11.8, 7.4))
    ax.axvline(0, color=GRID)
    ax.barh(np.arange(len(corr)), corr, height=.5, color=[ACCENT if v < 0 else INK for v in corr])
    for j, v in enumerate(corr):
        ax.text(v + (.025 if v >= 0 else -.025), j, f"{v:+.3f}", ha="left" if v >= 0 else "right", va="center")
    ax.set_yticks(np.arange(len(corr)), [names[x] for x in corr.index])
    ax.set(xlim=(-1.04, 1.04), xticks=[-1, -.5, 0, .5, 1])
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    save(fig, out, "correlations", "Training data  /  Correlation with season points",
         f"Pearson r   ·   {len(data['training'])} driver-seasons   ·   Smaller grid numbers indicate earlier starting positions",
         top=.8, left=.235)


def save(fig, out, name, title, subtitle, top=.84, left=.17, bottom=.105):
    fig.subplots_adjust(left=left, right=.96, bottom=bottom, top=top, wspace=.14)
    fig.text(.045, .944, title, size=19, weight="bold", va="top")
    fig.text(.045, .89 if top > .75 else .86, subtitle, size=11, color=SOFT, va="top")
    fig.savefig(out / (name + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def write_html(results, out):
    """所有指標均由 Python 算好，互動頁面不必連線。"""
    from selection import DEFAULT
    payload = {}
    for mode, item in results.items():
        dest = out if mode == DEFAULT else out / "comparisons" / mode
        obj = {k: json.loads(table.to_json(orient="records", double_precision=10))
               for k,table in item.items() if k != "training"}
        obj["train_n"] = len(item["training"])
        obj["n23"] = int(item["training"].year.eq(2023).sum())
        obj["n24"] = int(item["training"].year.eq(2024).sum())
        obj["plots"] = [base64.b64encode((dest/(n + ".png")).read_bytes()).decode() for n in PLOTS]
        payload[mode] = obj
    raw = json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    template = Path(__file__).with_name("template.html.in").read_text(encoding="utf-8")
    page = out / "index.html"
    page.write_text(template.replace("/*PAYLOAD*/null",raw),encoding="utf-8")
    return page
