"""把 TracingInsights 的原始 data.zip 裁成可隨專題離線使用的小型資料集。"""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHA = "8741d3a6c06fa141618aced64c4e19400103d9e947109a348e2f6d706d0e2fdb"


def prepare(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError("原始檔和輸出檔請使用不同路徑")
    if sha256(source.read_bytes()).hexdigest() != SHA:
        print("注意：這份資料和 2026-12-07 的快照不同，數值可能有修訂。")
    with ZipFile(source) as raw:
        def read(name, cols):
            with raw.open(name + ".csv") as f:
                return pd.read_csv(f, na_values=r"\N", usecols=cols.split())[cols.split()]

        races = read("races", "raceId year round date")
        races = races[races.year.between(2022, 2025)].sort_values(["year", "round"])
        history = races[races.year <= 2024]
        results = read("results", "raceId driverId constructorId positionText positionOrder rank statusId grid fastestLapSpeed position points")
        # 先投影到車手、車隊兩個欄位。排位、正賽名次、積分都不進當年預測資料。
        entry = results[["raceId", "driverId", "constructorId"]]
        grid = races[races["round"] == 1].merge(entry, on="raceId")
        grid = grid[["year", "date", "driverId", "constructorId"]].sort_values(["year", "driverId"])
        end = races.groupby("year").tail(1)
        standings = read("driver_standings", "raceId driverId points position")
        final = end[["raceId", "year"]].merge(standings, on="raceId")
        # 將 2025 最終成績獨立儲存，主程式完成預測後才讀。
        holdout = final.loc[final.year == 2025, ["driverId", "points", "position"]]
        old = results[results.raceId.isin(history.raceId)]
        drivers = read("drivers", "driverId code forename surname dob")
        teams = read("constructors", "constructorId name")
        status = read("status", "statusId status")
        qual = read("qualifying", "raceId driverId position")
        stops = read("pit_stops", "raceId driverId stop milliseconds")
        sprints = read("sprint_results", "raceId driverId constructorId points")
        team_points = read("constructor_standings", "raceId constructorId points")
        selected = {
            "races": history, "results": old, "opening_grid": grid[grid.year >= 2023],
            "drivers": drivers[drivers.driverId.isin(set(old.driverId) | set(grid.driverId) | set(holdout.driverId))],
            "constructors": teams[teams.constructorId.isin(set(old.constructorId) | set(grid.constructorId))],
            "qualifying": qual[qual.raceId.isin(history.raceId)],
            "sprint_results": sprints[sprints.raceId.isin(history.raceId)],
            "pit_stops": stops[stops.raceId.isin(history.raceId)],
            "status": status[status.statusId.isin(old.statusId)],
            "driver_standings": final.loc[final.year < 2025, ["raceId", "driverId", "points", "position"]],
            "constructor_standings": team_points[team_points.raceId.isin(end.loc[end.year < 2025, "raceId"])],
            "actual_2025": holdout.sort_values("driverId"),
        }
        if len(holdout) != 21 or len(grid[grid.year == 2025]) != 20 or len(history) != 68:
            raise ValueError("原始檔的年度或開季名單不完整，請核對版本。")
    with ZipFile(dest, "w") as archive:
        for name, df in selected.items():
            data = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
            archive.writestr(ZipInfo(name + ".csv"), data, compress_type=ZIP_DEFLATED)
            print(f"{name:24s}{len(df):5d} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始 data.zip 的位置")
    parser.add_argument("--out", type=Path, default=ROOT / "f1_data.zip")
    args = parser.parse_args()
    prepare(args.source, args.out)
