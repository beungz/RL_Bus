"""Check the trained RL networks with the full evaluator (sim/bus.py: mode choice + Frank-Wolfe re-assignment).

    py RL_Bus/tools/rl_full_check.py                 # every data/rl_run_b{budget}[_imp6][_suffix] folder with best.json
    py RL_Bus/tools/rl_full_check.py b150 b150_imp6_cap  # only these runs (folder name without rl_run_)

The full model applies the route capacity limit (bus.capacity_restraint) unless run with --no_capacity.

For each run's best.json and greedy.json (when present): delay saved against the existing network (PCU-h, peak),
PCU trips and net PCU-km removed (peak), riders by mode, fleet against the run's budget, and the routes whose peak
load is above capacity. Writes data/rl_full_check.json and prints one line per network.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import bus  # noqa: E402
import fast  # noqa: E402


def runs(names):
    """run folders in data/ (rl_run_b<budget>...) with a best.json, optionally only the named ones"""
    out = []
    for d in sorted((ROOT / "data").glob("rl_run_b*")):
        m = re.fullmatch(r"rl_run_(b(\d+)(_imp\d+)?(_[A-Za-z0-9]+)*)", d.name)
        if m and (d / "best.json").exists() and (not names or m.group(1) in names):
            out.append((m.group(1), int(m.group(2)), d))
    return out


def main(names):
    """re-score each run's best and greedy networks with the full model -> data/rl_full_check.json"""
    if "--no_capacity" in sys.argv:
        bus.P["capacity_limit"] = False
    names = [n for n in names if not n.startswith("--")]
    F = fast.Fast(); B = F.B
    ref = bus.evaluate(B, F.existing, F.asc, F.P_ref, "existing", F.share, F.pen)
    tot = sum(B.motor[s][:B.n - 1, :B.n - 1].sum() for s in bus.SEG_GROUP)
    path = ROOT / "data/rl_full_check.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() and names else {}
    for tag, budget, d in runs(names):
        for kind in ("best", "greedy"):
            if not (d / f"{kind}.json").exists():
                continue
            net = json.loads((d / f"{kind}.json").read_text(encoding="utf-8"))
            f2 = bus.evaluate(B, fast.to_full(F, net["network"]), F.asc, F.P_ref, f"rl_{tag}_{kind}", F.share, F.pen)
            sv = ref["delay_pcu_h_peak"] - f2["delay_pcu_h_peak"]
            over = [(x["route"], x["peak_load_pax_h"], x["peak_capacity_pax_h"]) for x in f2["routes"]
                    if x["peak_load_pax_h"] > x["peak_capacity_pax_h"]]
            fleet_new = net["fast"]["fleet"]                       # buses on the RL routes (what the budget limits)
            out[f"{tag}_{kind}"] = {
                "budget": budget, "fleet_rl_routes": fleet_new, "within_budget": fleet_new <= budget,
                "fleet_full_model": f2["fleet"], "fast_value": net["fast"]["value"], "full_saved": round(sv, 1),
                "full_pcu_trips_removed_peak": round(f2["pcu_trips_removed_peak"] - ref["pcu_trips_removed_peak"], 1),
                "full_pcu_km_removed_peak": ref["pcu_km_peak"] - f2["pcu_km_peak"],
                "riders_gained_by_mode_day": f2["riders_gained_by_mode_day"], "riders_day": f2["riders_day"],
                "boardings_day": f2["boardings_day"], "bus_km_day": f2["bus_km_day"],
                "share_of_motorised": f2["riders_day"] / tot, "over_capacity": over, "segments": f2["segments"],
                "routes": [{k: x[k] for k in ("route", "headway_min", "km_round_trip", "boardings_day", "peak_load_pax_h",
                                              "peak_capacity_pax_h", "fleet")} for x in f2["routes"]]}
            print(f"{tag:10s} {kind:6s} budget {budget} fleet {fleet_new} {'ok' if fleet_new <= budget else 'OVER BUDGET'}"
                  f"  fast {net['fast']['value']:.1f}  full saved {sv:.1f}  riders {f2['riders_day']:.0f}"
                  f"  over capacity {len(over)} routes", flush=True)
            path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
