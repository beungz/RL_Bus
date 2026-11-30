"""DOH station AADT for Phuket, 2560-2568 (2017-2025) -> RL_Bus/data/raw/doh_aadt_phuket_2560_2568.csv

    py RL_Bus/tools/doh_series.py "<folder with aadt-60.xlsx ... aadt-68.xlsx>"

Input: the DOH yearly AADT workbooks (Department of Highways, "ปริมาณการจราจรบนทางหลวง", aadt-60.xlsx to aadt-68.xlsx,
opendata.doh.go.th). Their Thai text is stored damaged (every Thai letter is "?"), so the Phuket stations are found by
highway number + control section, taken from the 2568 Phuket rows (data/raw/doh_aadt_2568_phuket.csv, readable Thai).
Only stations listed there are kept (this drops 402 km 5, which is on the Phang Nga side of the Sarasin bridge).

Writes one row per station and year: route, control, km, year (B.E.), vehicles (column "รวม", all classes except
motorcycles), motorcycles (column "สามล้อเครื่องและจักรยานยนต์").
"""
import csv
import sys
from pathlib import Path

import openpyxl

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main(folder):
    """read the DOH workbooks in folder and write the Phuket stations' yearly counts"""
    rows = list(csv.reader(open(RAW / "doh_aadt_2568_phuket.csv", encoding="utf-8-sig")))[1:]
    stations = {(r[0], r[1], r[3].strip()) for r in rows}
    out = []
    for y in range(60, 69):
        ws = openpyxl.load_workbook(Path(folder) / f"aadt-{y}.xlsx", read_only=True).worksheets[0]
        for r in list(ws.iter_rows(values_only=True))[1:]:
            if r[0] is None or r[1] is None or r[14] is None:
                continue
            k = (str(int(r[0])), str(int(r[1])).zfill(3), str(r[3]).strip())
            if k in stations:
                out.append([*k, 2500 + y, int(r[14]), int(r[17] or 0)])
    with open(RAW / "doh_aadt_phuket_2560_2568.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["route", "control", "km", "year_be", "vehicles", "motorcycles"]); w.writerows(out)
    print(len(out), "station-years")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python RL_Bus/tools/doh_series.py <folder with aadt-60.xlsx ... aadt-68.xlsx>")
    main(sys.argv[1])
