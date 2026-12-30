"""篩選以車手為單位。車隊改名不算，跨隊代打算。"""
from zipfile import ZipFile
import pandas as pd
import numpy as np
from model import DATA, FAMILY, B, C, LABELS, read_table, training_set, features, history, targets
from model import fit, design, metrics

DEFAULT = "opening"
LABEL = {"opening": "2022 至 2025 開季", "history": "只查 2022–2024",
         "full": "不排除"}


def appearances(path=DATA):
    """使用 2022–24 年逐站的車手和車隊，2025 僅用第一站名單。"""
    with ZipFile(path) as z:
        races = read_table(z, "races")[["raceId", "year", "round"]]
        past = read_table(z, "results")[["raceId", "driverId", "constructorId"]]
        entries = past.merge(races, on="raceId", validate="m:1").drop(columns="raceId")
        start = read_table(z, "opening_grid").query("year == 2025").drop(columns="date")
        frames = [entries, start.assign(round=1)]
        teams = read_table(z, "constructors")
        drivers = read_table(z, "drivers")[["driverId", "code", "surname"]]
    rows = pd.concat(frames, ignore_index=True).sort_values(["year", "round", "driverId"])
    rows = rows.merge(teams, on="constructorId", validate="m:1").merge(drivers, on="driverId", validate="m:1")
    rows["family"] = rows.constructorId.replace(FAMILY)
    return rows


def find_transfers(rows, mode):
    """同一段觀察期內出現過兩個以上車隊沿革，排除該車手在各年度的全部樣本。"""
    if mode == "history":
        rows = rows.loc[rows.year.between(2022, 2024)]
    elif mode == "opening":
        rows = rows.loc[rows.year.between(2022, 2024) | ((rows.year == 2025) & (rows["round"] == 1))]
    elif mode == "full":
        return set()
    else:
        raise ValueError("未知的篩選期間")

    team_counts = rows.groupby("driverId").family.nunique()
    return set(team_counts[team_counts > 1].index)


def exclude_drivers(tables, omitted):
    """移除出賽名單、積分目標與車手補值母體中的對應人員。保留各隊正式總分。"""
    grid, drivers, teams, stats, car, audit = tables
    grid = grid.loc[~grid.driverId.isin(omitted)].copy()
    stats = stats.loc[~stats.driverId.isin(omitted)].copy()
    return grid, drivers, teams, stats, car, audit


def ledger(rows, train, roster, omitted):
    """建立一人一列的篩選明細，列出每季出賽車隊、原訓練筆數、是否在首站名單。"""
    rows = rows[(rows.year < 2025) | (rows["round"] == 1)]
    frame = rows[["driverId", "code", "surname"]].drop_duplicates("driverId").set_index("driverId")
    for year in range(2022, 2026):
        frame["team_" + str(year)] = rows[rows.year == year].groupby("driverId").name.agg(
            lambda s: " → ".join(s.drop_duplicates()))
    frame["removed"] = frame.index.isin(omitted)
    frame["in_2025"] = frame.index.isin(roster.driverId)
    frame["train_rows_before"] = train.groupby("driverId").size().reindex(frame.index, fill_value=0)
    return frame.fillna("—").reset_index().sort_values("surname")


def run_models(tables, adjusted, omitted):
    """先算完預測。此函式不接受 2025 年終成績。"""
    regular = exclude_drivers(tables, omitted)
    train = training_set(regular)
    test = features(regular, 2025)
    if train.year.max() >= test.year.min() or {"actual", "official_rank"}.intersection(test.columns):
        raise ValueError("測試目標不應出現在預測階段")
    coeffs, details = [], []
    test["A"] = test.prev_points
    # 固定模型 B 的六項，C 額外加入六個個人變數。另重估移除車隊分數的對照。
    for name, cols in {"B":B, "C":C, "no_team":[x for x in B if x!="avg_constructor_points"]}.items():
        beta, estimates, info = fit(train, cols)
        test[name + "_raw"] = design(test, cols) @ beta
        test[name] = test[name + "_raw"].clip(lower=0)
        coeffs.append(estimates.assign(model=name))
        details.append(dict(model=name, **info))
    corrected = exclude_drivers(adjusted, omitted)
    beta, _, _ = fit(training_set(corrected), B)
    alt = features(corrected, 2025)
    alt["without_bonus"] = np.maximum(0, design(alt, B) @ beta)
    test = test.merge(alt[["driverId","without_bonus"]], on="driverId", validate="1:1")
    return train, test, pd.concat(coeffs,ignore_index=True), pd.DataFrame(details)


def before_scores(path=DATA):
    """三組開季可得的名單和模型。拿掉 2025 年終積分檔仍可獨立完成預測。"""
    tables = history(path)
    adjusted = history(path, remove_bonus=True)
    entries = appearances(path)
    result = {}
    for mode in ["full", "history", "opening"]:
        omitted = find_transfers(entries, mode)
        result[mode] = (entries, omitted, *run_models(tables, adjusted, omitted))
    return result, tables


def analyze(path=DATA):
    cases, tables = before_scores(path)
    actual = targets(tables, 2025, path)
    original, full_test = cases["full"][2:4]
    result = {}
    for mode, (rows, drop, train, test, coefs, diagnostics) in cases.items():
        status = ledger(rows, original, full_test, drop)
        prior = find_transfers(rows, "history")
        status["basis"] = np.select(
            [status.removed & status.driverId.isin(prior), status.removed],
            ["2022–24 跨隊", "2025 開季換隊"], default="保留")
        status.loc[~status.removed & ~status.in_2025, "basis"] = "未列 2025 首站"
        # 用原版的預測值篩出同一批人，才可以比較「是否重估」的差異。
        base = full_test[["driverId","B"]].rename(columns={"B":"unfiltered"})
        scored = test.merge(base,on="driverId",validate="1:1")
        scored = scored.merge(actual,on="driverId",how="left",validate="1:1").sort_values("official_rank")
        if scored.actual.isna().any():
            raise ValueError("部分實際積分缺漏")
        checks = []
        for name in ["unfiltered","A","B","C","no_team","without_bonus"]:
            scored["resid_"+name] = scored.actual - scored[name]
            scored["rank_"+name] = scored[name].rank(ascending=False,method="min").astype(int)
            checks.append(dict(model=name, train_n=0 if name=="A" else len(original if name=="unfiltered" else train),
                               n=len(scored), **metrics(scored.actual, scored[name])))
        scored["rank_actual"] = scored.official_rank.rank(method="min").astype(int)
        scored["gain"] = scored.resid_unfiltered.abs() - scored.resid_B.abs()
        summary = train[C+["actual"]].agg(["count","mean","std","var"]).T
        summary["pearson_r"] = train[C+["actual"]].corr()["actual"]
        summary.index.name="term"
        summary=summary.reset_index()
        summary["feature"] = summary.term.map(LABELS)
        result[mode] = dict(training=train, predictions=scored, comparison=pd.DataFrame(checks),
                            coefficients=coefs, diagnostics=diagnostics, roster=status, summary=summary)
    return result

