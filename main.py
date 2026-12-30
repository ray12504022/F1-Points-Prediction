"""F1 2025 轉隊篩選版。用 python main.py --open 重建離線報告。"""
import argparse
from pathlib import Path
import webbrowser
import pandas as pd
from selection import analyze, DEFAULT, LABEL
from report import draw_plots, write_html


def export(results, out):
    """主分析放 output，兩個對照名單放 comparisons，避免混用樣本。"""
    out.mkdir(exist_ok=True, parents=True)
    index = []
    for mode, item in results.items():
        dest = out if mode == DEFAULT else out / "comparisons" / mode
        dest.mkdir(exist_ok=True, parents=True)
        for key, frame in item.items():
            frame.to_csv(dest / (key+".csv"), index=False, float_format="%.10g", encoding="utf-8-sig")
        index.append(item["comparison"].assign(sample=mode, label=LABEL[mode]))
        draw_plots(item, dest)
    pd.concat(index, ignore_index=True).to_csv(out/"all_comparisons.csv", index=False,
                                                encoding="utf-8-sig", float_format="%.10g")
    return write_html(results, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="用瀏覽器開啟報告")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args()
    print("Filtering drivers by team history through the 2025 opening round ...", flush=True)
    results = analyze()
    main_data = results[DEFAULT]
    print("Training rows:", len(main_data["training"]), "| Test drivers:", len(main_data["predictions"]))
    print(main_data["comparison"].round(4).to_string(index=False))
    print("Generating charts and offline report ...", flush=True)
    page = export(results,args.out.resolve())
    print("Report:", page)
    if args.open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()

