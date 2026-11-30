"""Fit the dense-area speed and capacity factors to the OTP floating-car speeds -> town_speed, town_cap in base_params.json

    py RL_Bus/sim/speeds.py           (after calibrate.py and odme.py; then run odme.py again)

For every (town_speed, town_cap) on the grid: build the network with these factors, run the calibrated demand with the
ODME factors (data/od_factor.npy), and compare the peak-hour speeds on the three OTP FY2566 floating-car routes
(calibrate.SPEED_ROUTES, Table 6.3-121):
    error = sum over routes of ln(model speed / observed speed)^2
The pair with the smallest error is kept. The counts are re-fitted afterwards by odme.py, because the flows move a
little when the town roads change.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import calibrate as CB  # noqa: E402
import model as MD  # noqa: E402
import odme  # noqa: E402

SPEED_GRID = (0.55, 0.65, 0.75, 0.85, 1.0)
CAP_GRID = (0.6, 0.75, 0.9)


def evaluate(p, F):
    """error of the modelled floating-car speeds for town speed and capacity factors F"""
    M = MD.Model(p).run(feedback=2, fw_iters=25, verbose=False)
    M.persons0 = {s: T.copy() for s, T in M.persons.items()}; M.trucks0 = M.trucks_od.copy(); M.ext0 = M.ext_od.copy()
    odme.reassign(M, F)
    sp = CB.checks(M)["speeds"]
    err = sum(math.log(s["model_peak_kmh"] / s["OTP_floating_car_kmh"]) ** 2 for s in sp)
    return err, sp, M


def main():
    """grid search of the town speed and capacity factors against the floating-car speeds -> data/speeds_fit.json"""
    p = json.loads((DATA / "base_params.json").read_text(encoding="utf-8"))
    F = np.load(DATA / "od_factor.npy").astype(float)
    grid = []
    for vs in SPEED_GRID:
        for vc in CAP_GRID:
            q = json.loads(json.dumps(p)); q["town_speed"], q["town_cap"] = vs, vc
            err, sp, M = evaluate(q, F)
            grid.append({"town_speed": vs, "town_cap": vc, "error": round(err, 4), "dense_links": int(M.dense.sum()),
                         "speeds_kmh": [s["model_peak_kmh"] for s in sp], "delay_pcu_h": round(M.G.delay(M.flow))})
            print(grid[-1], flush=True)
    best = min(grid, key=lambda g: g["error"])
    p["town_speed"], p["town_cap"] = best["town_speed"], best["town_cap"]
    (DATA / "base_params.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    (DATA / "speeds_fit.json").write_text(json.dumps({"observed_kmh": [r[4] for r in CB.SPEED_ROUTES], "routes": [r[0] for r in CB.SPEED_ROUTES],
                                                      "grid": grid, "best": best}, indent=1), encoding="utf-8")
    print("best", best)


if __name__ == "__main__":
    main()
