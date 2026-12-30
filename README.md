

[點此開啟 F1 車手年度積分預測系統](https://ray12504022.github.io/F1-Points-Prediction/output/index.html)

# 2025 F1 車手年度積分預測

排除曾經轉隊的車手，再用上一季的表現預測下一季的年度積分，誤差會變小嗎？我用兩種訓練名單估計相同的六變數模型，固定以 **2025 年首站的同一批 12 位車手** 評分。重訓後，平均絕對誤差從 60.82 分降到 43.25 分。8 位車手的預測更接近實際積分，4 位的誤差增加。

![依 12 位驗證車手的官方年終排名排列。紅線為實際成績，藍綠線為預測。](output/points.png)

## 執行方式

解壓縮後，用瀏覽器開啟 [output/index.html](output/index.html) 可離線操作。若在 GitHub 上查看，請先下載專案並解壓縮。保留專案內的 `f1_data.zip`，程式可直接讀取裡面的 CSV。

建議使用 Python 3.11 或 3.12。在放有 `main.py` 的資料夾開啟終端機，第一次先安裝套件，再執行專題。

```bash
python -m pip install -r requirements.txt
python main.py --open
```

Windows 可將 `python` 換成 `py -3`，安裝完成後也可雙擊 `run_windows.bat`。macOS 與 Linux 可使用 `python3`。省略 `--open` 只輸出檔案，改用 `python main.py --out output2` 可另外保留一份結果。

## 篩選規則

以 2022 至 2024 年逐站正賽紀錄及 2025 年首站車隊為範圍。依車手編號分組，把更名前後的同一支車隊對應到相同編號。代表過兩支以上車隊的車手，所有年度的個人資料都從主模型的訓練、個人缺值補值和驗證名單移除。另留未篩選資料作對照。

- 2022–2024 年曾跨隊的 6 人為 Alonso、Gasly、Hülkenberg、Ricciardo、de Vries、Bearman。同年跨隊代打也算，例如 Bearman。
- 納入 2025 年首站後再排除 Hamilton、Sainz、Ocon、Lawson。Hülkenberg 先前已符合條件，只計一次。共 10 人中有 8 人在 2025 年首站名單上，另兩人是 Ricciardo 和 de Vries。
- Alfa Romeo 和 Sauber 視為同隊，AlphaTauri 和 RB 也視為同隊。RB 和 Red Bull 分開。Tsunoda 保留，首站之後的變動不回溯。
- 沒有跨隊紀錄的新秀保留。驗證名單為 Norris、Verstappen、Piastri、Russell、Leclerc、Antonelli、Albon、Hadjar、Stroll、Tsunoda、Bortoleto、Doohan。每位車手在該組內排名，另列全季官方名次。

互動頁面上方提供三種範圍。每一橫列只比較同一批人的絕對誤差，跨列的驗證名單不同。

| 查核期間 | 訓練筆數 | 驗證人數 | 原模型 MAE | 本組 B 模型 MAE |
| --- | ---: | ---: | ---: | ---: |
| **2022 至 2025 開季** | **26** | **12** | **60.82** | **43.25** |
| 只查 2022–2024 | 32 | 16 | 64.12 | 62.71 |
| 不排除 | 40 | 20 | 58.67 | 58.67 |

## 預測和驗證

1. 用 2022 年的表現預測 2023 年年終積分，用 2023 年的表現預測 2024 年年終積分。篩選後各有 13 筆，同一位車手可出現兩次。
2. 模型 A 沿用前一年積分。主模型 B 用開季年齡、年齡平方、上季平均起跑順位、最快單圈平均速度、開季車隊上季積分除以兩席及上季平均進站時間。用 NumPy 的 `lstsq` 估計含截距的普通最小平方法模型，依車手分群計算 CR1 穩健標準誤，使用 SciPy 計算 t 與 Wald F 檢定。
3. 起跑格 0 和無效速度設為缺值。進站時間以秒計，限大於 0 且不超過 120 秒，先按每場取平均再按全年取平均。這個數值包含車輛通過維修區的時間。缺少個人表現資料時以該組上季中位數補值，缺席上季者的個人積分設為 0。車隊實力採完整官方總分，包含搭檔的貢獻。
4. 模型 C 另加上季積分、平均排位、最快圈平均名次、退賽率、正賽名次標準差和缺少歷史紀錄的指標。轉隊指標和新舊隊積分差在主樣本中沒有變化，因此不納入。各組使用相同的變數規格。
5. 用 2024 年表現及 2025 年開季資料產生預測，負分設為 0，保留原始值供查核。三組都預測完才讀入 `actual_2025.csv`。誤差為實際減去預測，正值代表低估。MAE 是絕對誤差的平均值，RMSE 是誤差平方平均後取平方根。預測 R² 的分母為驗證組積分對該組平均的離差平方和。

| 同一批 12 人 | MAE | RMSE | 預測 R² |
| --- | ---: | ---: | ---: |
| 原六變數模型（40 筆） | 60.82 | 67.97 | 0.8287 |
| A　沿用上季積分 | 55.33 | 73.22 | 0.8013 |
| **B　排除轉隊者後重訓** | **43.25** | **50.21** | **0.9065** |
| C　另加六項個人資料 | 89.60 | 103.59 | 0.6022 |
| B　移除車隊積分 | 49.64 | 67.64 | 0.8304 |
| B　扣除歷年最快圈加分 | 43.94 | 50.54 | 0.9053 |

最後一列從 2022–2024 年車手和車隊總分中扣除實際取得的最快圈加分，保留最快單圈速度。2025 年的真實積分不作調整。不同年度的比賽場次或規則細節仍可能影響結果。

**研究限制**　這是事後選定名單、模擬 2025 年開季資訊的單季回測。13 位車手提供的 26 筆訓練觀測無法涵蓋所有情況。季中換隊、失去席位以及新秀資料不足都會影響預測。結果不能證明轉隊造成誤差，也不宜推論至其他賽季或全體車手。

## 程式與輸出

| 檔案 | 用途 |
| --- | --- |
| [main.py](main.py) | 重建三組結果，輸出 CSV、統計圖和離線展示頁。 |
| [selection.py](selection.py) | `find_transfers` 找出跨隊車手，`exclude_drivers` 移除個人觀測，`before_scores` 產生預測，`analyze` 合併真實成績。 |
| [model.py](model.py) | 整理前一年表現、核對年度積分、估計迴歸和誤差。 |
| [report.py](report.py)、[template.html.in](template.html.in) | 使用 Matplotlib 繪圖，將結果寫入離線頁面。 |
| [output/roster.csv](output/roster.csv) | 逐年車隊、篩選原因、原訓練筆數與首站資格。 |
| [output/training.csv](output/training.csv)、[output/predictions.csv](output/predictions.csv) | 訓練樣本與逐人預測、實際值、名次、誤差。正的 `gain` 代表絕對誤差縮小。 |
| [output/comparison.csv](output/comparison.csv)、[output/all_comparisons.csv](output/all_comparisons.csv) | 主分析與三組比較。完整對照檔放在 `output/comparisons/`。 |
| [output/coefficients.csv](output/coefficients.csv)、[output/diagnostics.csv](output/diagnostics.csv)、[output/summary.csv](output/summary.csv) | 迴歸係數、檢定、描述統計與積分的相關性。 |
| [test_model.py](test_model.py) | 執行 `python -m unittest -v` 共 10 項測試，包括移除年終榜後能否取得相同預測。 |

## 資料與參考文獻

- 計量經濟學第 9 組，課堂簡報《F1 賽事積分預測：以 2023 年預測 2024 年》、第九組書面報告第 4 至 8 頁及課堂 R 程式。沿用選題、變數與圖表設計，調整資料單位、預測時點和檢定方式。
- [TracingInsights / RaceData，2026-12-07 快照](https://github.com/TracingInsights/RaceData/releases/tag/data-e3dc87c) 整理自 [jtrotman / Formula 1 Race Data](https://www.kaggle.com/datasets/jtrotman/formula-1-race-data)，近期資料由 [jolpica-f1](https://github.com/jolpica/jolpica-f1) 提供，亦包含 Ergast 的歷史資料。資料經篩選年份、刪減欄位、分離名單與目標、統計彙整及繪圖。資料與衍生成果按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 非商業、相同方式分享，並遵守 [jolpica-f1 使用條款](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md)。本專題與 F1 官方無隸屬關係。
- 可選擇[下載原始 data.zip](https://github.com/TracingInsights/RaceData/releases/download/data-e3dc87c/data.zip)，再執行 `python prepare_data.py data.zip` 重建小型資料包。日常執行無須下載。原始檔的 SHA-256 為 `8741d3a6c06fa141618aced64c4e19400103d9e947109a348e2f6d706d0e2fdb`。
- 官方積分核對可查閱 [2024 年度榜](https://www.formula1.com/en/results/2024/drivers) 與 [2025 年度榜](https://www.formula1.com/en/results/2025/drivers)。
- Bansal, A. 等（2025）。[Advanced Machine Learning Approaches for Formula 1 Race Performance Prediction: A Comprehensive Analysis of Championship Point Forecasting](https://www.researchgate.net/publication/394015807)。此文提供選題背景，以上結果均由本專題的線性模型與資料計算。

- [衝刺賽場次變化](https://corp.formula1.com/formula-1-announces-venues-for-six-f1-sprint-events-in-2023/)、[2025 賽曆](https://www.formula1.com/en/latest/article/fia-and-formula-1-announces-calendar-for-2025.48ii9hOMGxuOJnjLgpA5qS)、[2024 摩納哥站成績](https://www.formula1.com/en/results/2024/races/1236/monaco/race-result)。
- 車隊更名及異動核對可查閱 [AlphaTauri 更名](https://www.formula1.com/en/latest/article/alphatauri-rebrand-confirmed-for-2024-season-as-new-team-name-revealed.4xAWHWI66d5L9mFELLGb6J)、[Sauber 沿革](https://www.formula1.com/en/latest/article/sauber-new-team-name-palace-f1-team-kick-alfa-romeo.3ExVqWTCT8pd7MEd71V5DK)、[Bearman 車手資料](https://www.formula1.com/en/drivers/oliver-bearman) 和 [Tsunoda 季中換隊報導](https://www.formula1.com/it-IT/latest/article/it-just-needs-more-time-tsunoda-explains-not-easy-process-of-adapting-to-red.6wKGCFGK4Xofv5iky28pyp)。
