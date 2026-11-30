"""Traffic zones and their trip-ends a day, from the raw place and population tables -> RL_Bus/data/zones.json

    py RL_Bus/sim/zones.py

Zone = H3 resolution-8 hexagon (about 0.74 km2, 460 m edge), the grid of the Kontur population data.
For every place p in data/raw/places.csv:   trip_ends(p) = value(p) x factor(p)
  (value = rooms, beds-based visits, students, passengers a year, visits a day; factor = trip-ends per unit, see README)
and for every hexagon with people:          trip_ends = population x TRIP_ENDS_PER_RESIDENT
Trip-ends are summed per hexagon and per group (residents, tourist_stay, attractions, food_night, retail, services,
transport); population and education (school and university trip-ends, a part of services) are kept as extra fields.
Hexagons with no trip-ends are dropped. The result is checked against the parent study's cells
(data/raw/zones_check.json) when that file is present.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
GROUPS = ["residents", "tourist_stay", "attractions", "food_night", "retail", "services", "transport"]
TRIP_ENDS_PER_RESIDENT = 2.0      # home-end trip-ends per person per day (one trip out, one back)


def build():
    """zones (H3 cells) with trip-ends by activity from places and population"""
    cells = defaultdict(lambda: defaultdict(float)); ll = {}
    with open(RAW / "population.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cells[r["h3"]]["residents"] += float(r["population"]) * TRIP_ENDS_PER_RESIDENT
            cells[r["h3"]]["population"] += float(r["population"])
            ll[r["h3"]] = (float(r["lat"]), float(r["lon"]))
    with open(RAW / "places.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            te = float(r["value"]) * float(r["factor"])
            cells[r["h3"]][r["group"]] += te
            if r["kind"] in ("school", "university", "college"):
                cells[r["h3"]]["education"] += te          # part of services; kept apart for school trips
            ll.setdefault(r["h3"], None)
    import h3
    out = []
    for c, d in cells.items():
        act = sum(d[g] for g in GROUPS)
        if act <= 0:
            continue
        la, lo = h3.cell_to_latlng(c)
        out.append({"h3": c, "lat": round(la, 5), "lon": round(lo, 5), "activity": round(act), **{g: round(d[g]) for g in GROUPS},
                    "population": round(d["population"], 1), "education": round(d["education"])})
    out.sort(key=lambda z: z["h3"])
    return out


def main():
    """build the zones -> data/zones.json, and print totals and checks"""
    z = build()
    (DATA / "zones.json").write_text(json.dumps(z), encoding="utf-8")
    tot = {g: sum(c[g] for c in z) for g in GROUPS}
    print(f"{len(z)} zones; trip-ends a day:", {g: f"{v:,}" for g, v in tot.items()})
    chk = RAW / "zones_check.json"
    if chk.exists():
        ref = json.loads(chk.read_text(encoding="utf-8"))
        key = lambda c: (round(c["lat"], 4), round(c["lon"], 4))
        R = {key(c): c for c in ref}
        diff = max((abs(c[g] - R[key(c)][g]) for c in z if key(c) in R for g in GROUPS), default=0)
        print(f"check vs parent study: {len(ref)} zones there, {sum(key(c) in R for c in z)} matched, max difference {diff} trip-ends")


if __name__ == "__main__":
    main()
