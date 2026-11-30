"""Full-model check of the networks with the route fixes from the manual review (1 Dec 2026) -> data/review_full_check.json

    py RL_Bus/tools/review_full_check.py               # the three reviewed routes
    py RL_Bus/tools/review_full_check.py --all-fixed   # every route fixed by tools/review_fix.py (added to the same file)
    py RL_Bus/tools/review_full_check.py --all-fixed --returns   # plus the return trips in data/review_backs/, each with
                                                                 # its own road paths where the review changed them

Networks (everything else as the agent built it, same headways):
- 200 buses (data/rl_run_b200_cap_shape2/best.json), R3 starting at Lomprayah Bus Terminal: its first node (the U-turn
  on Chaofah Tawantok Road 0.53 km beyond the terminal) dropped; Big C and the short in-and-out runs kept;
- 300 buses (data/rl_run_b300_cap_shape2/best.json), R6 as the one-way loop Jungle Xtrem - (fruit market stop) -
  Wat Chalong - Jungle Xtrem [41, 13, 41], and R8 from Central Phuket Floresta to the night market via Simon Cabaret
  [2, 176, 323, 140, 324, 151, 144, 188, 187, 30, 69].
Each is evaluated as is and with the fixes, with the full model (sim/bus.py: mode choice, Frank-Wolfe, capacity
limit), as tools/rl_full_check.py does. OTP's 10 routes: 128.4 PCU-h saved with 175 buses (README).
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "sim")); sys.path.insert(0, str(ROOT / "tools"))
import bus  # noqa: E402
import fast  # noqa: E402


def main():
    """full-model scores of the reviewed networks -> data/review_full_check.json"""
    F = fast.Fast(); B = F.B
    ref = bus.evaluate(B, F.existing, F.asc, F.P_ref, "existing", F.share, F.pen)
    n200 = json.loads((DATA / "rl_run_b200_cap_shape2/best.json").read_text(encoding="utf-8"))["network"]
    n300 = json.loads((DATA / "rl_run_b300_cap_shape2/best.json").read_text(encoding="utf-8"))["network"]
    f200 = copy.deepcopy(n200); f200[2]["nodes"] = f200[2]["nodes"][1:]
    f300 = copy.deepcopy(n300); f300[5]["nodes"] = [41, 13, 41]
    f300[7]["nodes"] = [2, 176, 323, 140, 324, 151, 144, 188, 187, 30, 69]
    cases = [("200 buses, as trained", 200, n200), ("200 buses, R3 fixed", 200, f200),
             ("300 buses, as trained", 300, n300), ("300 buses, R6 and R8 fixed", 300, f300)]
    out = {}
    if "--all-fixed" in sys.argv:                 # every route fixed (tools/review_fix.py -> data/review_fixed.json)
        X = json.loads((DATA / "review_fixed.json").read_text(encoding="utf-8"))
        out = json.loads((DATA / "review_full_check.json").read_text(encoding="utf-8"))
        cases = [("200 buses, all routes fixed", 200, X["200"]["network"]), ("300 buses, all routes fixed", 300, X["300"]["network"])]
        if "--returns" in sys.argv:              # plus the return-trip fixes of the second review (data/review_backs/)
            for f in sorted((DATA / "review_backs").glob("*.json")):
                b_, rk = f.stem.split("_"); d = json.loads(f.read_text(encoding="utf-8")); r = X[b_[1:]]["network"][int(rk[1:]) - 1]
                r["back"] = d["back"]; r["back_paths"] = d["back_paths"]      # a return's own road paths (fast.py back_paths)
            cases = [("200 buses, all fixed + return trips", 200, X["200"]["network"]),
                     ("300 buses, all fixed + return trips", 300, X["300"]["network"])]
    for name, budget, net in cases:
        fr = F.evaluate(net)
        f2 = bus.evaluate(B, fast.to_full(F, net), F.asc, F.P_ref, name, F.share, F.pen)
        sv = ref["delay_pcu_h_peak"] - f2["delay_pcu_h_peak"]
        row = {"budget": budget, "fleet": fr["fleet"], "fast_delay_saved": round(fr["delay_saved_pcu_h"], 1),
               "full_saved": round(sv, 1), "full_pcu_trips_removed_peak": round(f2["pcu_trips_removed_peak"] - ref["pcu_trips_removed_peak"], 1),
               "full_pcu_km_removed_peak": round(ref["pcu_km_peak"] - f2["pcu_km_peak"]), "riders_day": round(f2["riders_day"]),
               "routes": [{k: x[k] for k in ("route", "headway_min", "km_round_trip", "boardings_day", "peak_load_pax_h",
                                             "peak_capacity_pax_h", "fleet")} for x in f2["routes"]], "network": net}
        out[name] = row
        print(f"{name:28s} fleet {row['fleet']:3d}/{budget}  full delay saved {sv:6.1f} PCU-h  PCU trips {row['full_pcu_trips_removed_peak']:7.1f}"
              f"  PCU-km {row['full_pcu_km_removed_peak']:6d}  riders/day {row['riders_day']}", flush=True)
        (DATA / "review_full_check.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("OTP 10 routes: 128.4 PCU-h, 175 buses")


if __name__ == "__main__":
    main()
