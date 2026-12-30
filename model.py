"""F1 年度積分預測。先建立前一季表現，再用普通最小平方法估計年度積分。"""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, f as fisher_f

DATA = Path(__file__).resolve().with_name("f1_data.zip")
# 同一支隊伍歷年可能改名。用於判斷轉隊及對照歷史實力，不改動原始名稱或積分。
FAMILY = {51: 15, 213: 5, 215: 5}  # Alfa Romeo → Sauber，AlphaTauri → RB
# 模型 B 延續第 9 組《F1 賽事積分預測》的六個解釋變數。
B = ["age", "age_sq", "grid", "fastestLapSpeed", "avg_constructor_points", "avg_pit_duration"]
# 篩選掉轉隊者後，轉隊指標與新舊隊分差會變成常數，不納入迴歸。
C = B + ["prev_points", "qual_mean", "lap_mean", "dnf_rate", "finish_sd", "no_history"]
LABELS = {
    "intercept": "截距", "age": "開季年齡", "age_sq": "年齡平方", "grid": "平均起跑順位",
    "fastestLapSpeed": "最快單圈平均速度 (km/h)", "avg_constructor_points": "車隊每席平均積分",
    "avg_pit_duration": "平均進站時間 (秒)", "prev_points": "上季積分", "qual_mean": "平均排位",
    "lap_mean": "最快圈平均名次",
    "dnf_rate": "退賽率", "finish_sd": "正賽名次標準差", "no_history": "缺上季紀錄",
    "actual": "當季積分"
}

def read_table(z, name):
    with z.open(name + ".csv") as f:
        return pd.read_csv(f)


def point_audit(season, results, sprints, scores, car):
    """核對 2022–24 的實際加分。這三季每站都適用下列正賽名次分。"""
    base = dict(enumerate([25, 18, 15, 12, 10, 8, 6, 4, 2, 1], start=1))
    race = results.merge(season, on="raceId", validate="m:1")
    short = sprints.merge(season, on="raceId", validate="m:1")
    race["placing_points"] = race.position.map(base).fillna(0)
    race["bonus"] = race.points - race.placing_points
    # 並非每場都有最快圈得分。2024 摩納哥的圈速排名缺漏，改用實得分和名次分的差核對。
    if not race.bonus.isin([0, 1]).all() or race.groupby("raceId").bonus.sum().max() > 1:
        raise ValueError("正賽計分超出此三季適用的範圍，請核對原始資料")
    if (race.bonus.eq(1) & race["rank"].gt(1)).any():
        raise ValueError("名次分差與最快圈排名不一致")
    for table, who in [(scores, "driverId"), (car, "constructorId")]:
        keys = ["year", who]
        check = race.groupby(keys).points.sum().add(short.groupby(keys).points.sum(), fill_value=0)
        if not np.allclose(check.reindex(table.set_index(keys).index, fill_value=0), table.points):
            raise ValueError("正賽與衝刺賽加總不等於年終積分")
        bonus = race.groupby(keys).bonus.sum()
        table["bonus"] = bonus.reindex(table.set_index(keys).index, fill_value=0).to_numpy()
    audit = race.groupby("year").agg(races=("raceId","nunique"), fastest_lap_points=("bonus","sum"),
                                      regular_points=("placing_points","sum"))
    audit["sprints"] = short.groupby("year").raceId.nunique()
    audit["sprint_points"] = short.groupby("year").points.sum()
    return audit.reset_index()


def history(path=DATA, remove_bonus=False):
    """每年每位車手一列。這個函式不讀取 2025 的實際積分。"""
    with ZipFile(path) as z:
        races, results, drivers, teams, grid, qual, status, ds, cs, stops, sprints = [
            read_table(z, name) for name in (
                "races", "results", "drivers", "constructors", "opening_grid",
                "qualifying", "status", "driver_standings", "constructor_standings", "pit_stops", "sprint_results"
            )
        ]
    if set(races.year) != {2022, 2023, 2024} or set(grid.year) != {2023, 2024, 2025}:
        raise ValueError("資料只允許 2022–2024 年歷史賽果及 2023–2025 年首站名單")
    if grid.duplicated(["year", "driverId"]).any():
        raise ValueError("請檢查資料年份或開季名單")
    season = races[["raceId", "year", "round"]]
    final = season.sort_values("round").groupby("year").tail(1)
    scores = final.merge(ds, on="raceId", validate="1:m")
    car = final.merge(cs, on="raceId", validate="1:m")
    audit = point_audit(season, results, sprints, scores, car)
    if remove_bonus:
        # 對照分析只扣已發放的最快圈加分，保留衝刺賽與最快單圈速度欄位。
        scores["points"] = scores.points - scores.bonus
        car["points"] = car.points - car.bonus
    car["family"] = car.constructorId.replace(FAMILY)
    car = car[["year", "family", "points"]].rename(columns={"points": "team_points"})

    # 排位成績用 qualifying 的 position。賽車罰退後的發車位並不等於排位。
    q = qual.merge(season, on="raceId", validate="m:1")
    key = ["year", "driverId"]
    q_avg = q.groupby(key).position.mean().rename("qual_mean")
    # 進站紀錄先在同一場內取平均，再併回一人一場的資料。
    # 以 120 秒為上限，降低長時間中斷的影響。沒有有效進站者不當作零秒。
    stops["seconds"] = stops.milliseconds / 1000
    pit = (stops.loc[stops.seconds.gt(0) & stops.seconds.le(120)]
           .groupby(["raceId", "driverId"], as_index=False).seconds.mean())
    runs = (results.merge(season, on="raceId", validate="m:1")
            .merge(pit, on=["raceId", "driverId"], how="left", validate="1:1")
            .merge(status, on="statusId", validate="m:1").sort_values("round"))
    # 排名 0 或空值代表沒有可用圈速。用同場排名避免直接比較不同賽道的秒數。
    runs["lap_rank"] = runs["rank"].where(runs["rank"] > 0)
    # 正賽起跑位可能受罰退影響。0 沒有可比較的起跑格，不能當成比桿位更好。
    runs["grid"] = runs.grid.where(runs.grid > 0)
    runs["fastestLapSpeed"] = runs.fastestLapSpeed.where(runs.fastestLapSpeed > 0)
    runs["retired"] = runs.positionText.eq("R")
    runs["family"] = runs.constructorId.replace(FAMILY)
    valid = runs[~runs.positionText.isin(["W", "D", "E"])
                 & ~runs.status.isin(["Withdrew", "Disqualified", "Excluded"])]
    summaries = valid.groupby(key).agg(
        grid=("grid", "mean"), fastestLapSpeed=("fastestLapSpeed", "mean"),
        avg_pit_duration=("seconds", "mean"),
        starts=("raceId", "size"), lap_mean=("lap_rank", "mean"),
        dnf_rate=("retired", "mean"), finish_sd=("positionOrder", "std"),
        old_family=("family", "last"), old_team_id=("constructorId", "last")
    ).join(q_avg, how="outer").reset_index()
    stats = (scores[key + ["points", "position"]].merge(summaries, how="left", on=key,
                                                        validate="1:1"))

    return grid, drivers, teams, stats, car, audit


def features(tables, year):
    """只取目標年第一站的名單與日期。所有表現欄位都限定在 year - 1。"""
    grid, drivers, teams, stats, car, _ = tables
    prev = stats[stats.year == year - 1].copy()
    cars = car[car.year == year - 1]
    if prev.empty or cars.empty:
        raise ValueError("缺少前一季資料")
    frame = grid.loc[grid.year == year].merge(drivers, on="driverId", validate="1:1")
    frame = frame.merge(teams, on="constructorId", validate="m:1").rename(columns={"name": "team"})
    frame["family"] = frame.constructorId.replace(FAMILY)
    frame = frame.merge(cars.drop(columns="year"), on="family", how="left", validate="m:1")
    frame = frame.merge(prev.drop(columns=["year", "position"]).rename(columns={"points": "prev_points"}),
                        on="driverId", how="left", validate="1:1")
    frame["age"] = (pd.to_datetime(frame.date) - pd.to_datetime(frame.dob)).dt.days / 365.2425
    frame["age_sq"] = frame.age ** 2
    frame["no_history"] = frame.prev_points.isna().astype(int)
    frame["prev_points"] = frame.prev_points.fillna(0)
    frame["starts"] = frame.starts.fillna(0).astype(int)
    for col in ["grid", "fastestLapSpeed", "avg_pit_duration", "qual_mean", "lap_mean", "dnf_rate", "finish_sd"]:
        frame[col + "_imputed"] = frame[col].isna().astype(int)
        frame[col] = frame[col].fillna(prev[col].median())
    frame["team_points"] = frame.team_points.fillna(cars.team_points.median())
    # 上季年度車隊總分除以兩個正式席位。這季的總分會包含預測目標，不能放進 X。
    frame["avg_constructor_points"] = frame.team_points / 2
    frame["old_team"] = frame.old_team_id.map(teams.set_index("constructorId").name).fillna("—")
    if frame.empty or not np.isfinite(frame[C]).all().all():
        raise ValueError(f"{year} 特徵有缺值")
    ids = ["year", "driverId", "code", "surname", "team", "old_team", "starts", "team_points"]
    return frame[ids + C + [col for col in frame if col.endswith("_imputed")]]


def targets(tables, year, path=DATA):
    if year == 2025:
        with ZipFile(path) as z:
            table = read_table(z, "actual_2025")
    else:
        table = tables[3].loc[tables[3].year == year, ["driverId", "points", "position"]]
    return table.rename(columns={"points": "actual", "position": "official_rank"})


def training_set(tables):
    rows = []
    # 剔除之前最多 40 筆。
    for year in [2023, 2024]:
        rows.append(features(tables, year).merge(targets(tables, year), on="driverId",
                                                how="left", validate="1:1"))
    data = pd.concat(rows, ignore_index=True)
    if data.actual.isna().any():
        raise ValueError("訓練樣本缺少目標值")
    return data


def design(frame, columns):
    return np.column_stack([np.ones(len(frame)), frame[columns].to_numpy(dtype=float)])


def fit(train, columns):
    """最小平方法，並以車手為群組估計穩健標準誤，容許同一車手跨季誤差相關。"""
    X = design(train, columns)
    y = train.actual.to_numpy(float)
    n, k = X.shape
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != k:
        raise ValueError("設計矩陣不滿秩，請檢查共線性。")
    residual = y - X @ beta
    # CR1 sandwich covariance。每位車手先加總 X_i * residual_i，再求外積和。
    group = train.driverId.to_numpy()
    U = pd.DataFrame(X * residual[:, None]).groupby(group).sum().to_numpy()
    g = len(U)
    # 避免直接反轉 X.T @ X 造成尺度上的數值誤差。
    inv = np.linalg.pinv(X)
    bread = inv @ inv.T
    influence = U @ bread
    cov = (g / (g - 1)) * ((n - 1) / (n - k)) * (influence.T @ influence)
    se = np.sqrt(np.maximum(0, np.diag(cov)))
    t_stat = np.divide(beta, se, out=np.full(k, np.nan), where=se > 0)
    p = 2 * student_t.sf(np.abs(t_stat), df=g - 1)
    table = pd.DataFrame({"term": ["intercept"] + columns, "beta": beta, "cluster_se": se,
                          "t": t_stat, "p": p, "n": n, "driver_clusters": g})
    table["feature"] = table.term.map(LABELS)
    # 同一套群聚共變異數也用於聯合檢定，排除截距項。
    def wald(indices):
        v = cov[np.ix_(indices, indices)]
        q = len(indices)
        b = beta[indices]
        if np.linalg.matrix_rank(v) < q:
            return np.nan, np.nan
        F = float(b @ np.linalg.solve(v, b) / q)
        return F, fisher_f.sf(F, q, g - 1)

    F, F_p = wald(list(range(1, k)))
    age_idx = [1 + columns.index(c) for c in ["age", "age_sq"] if c in columns]
    age_F, age_p = wald(age_idx) if age_idx else (np.nan, np.nan)
    r2 = metrics(y, X @ beta)["R2"]
    info = dict(n=n, drivers=g, k=k-1, R2_train=r2, adj_R2=1-(1-r2)*(n-1)/(n-k),
                F=F, df1=k-1, df2=g-1, F_p=F_p, age_F=age_F, age_df=len(age_idx), age_p=age_p)
    if len(age_idx) == 2 and abs(beta[age_idx[1]]) > 1e-12:
        vertex = -beta[age_idx[0]] / (2 * beta[age_idx[1]])
        info["vertex_in_sample"] = bool(train.age.min() <= vertex <= train.age.max())
        info["vertex_age"] = vertex if info["vertex_in_sample"] else np.nan
    return beta, table, info


def metrics(actual, prediction):
    y = np.asarray(actual, float)
    err = y - np.asarray(prediction, float)
    denominator = np.sum((y - y.mean()) ** 2)
    return {"MAE": np.mean(abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
            "R2": 1 - (err @ err) / denominator if denominator else np.nan}


