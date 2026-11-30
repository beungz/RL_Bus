"""OTP's 10 routes (no LRT) at another flat fare, against the existing network at 15 baht -> data/bus_otp_no_lrt_<fare>baht.json

    py RL_Bus/tools/otp_fare_check.py [fare]        (default 30)

Same full model as sim/bus.py (capacity limit on, constants and B_E / B_L from data/new_service.json). The reference
network and the mode-choice reference probabilities stay at the 15-baht fare; only the OTP routes' fare changes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import bus  # noqa: E402


def main(fare):
    """OTP's routes without the LRT at the given fare -> data/bus_otp_no_lrt_<fare>baht.json"""
    B = bus.Base(); S = bus.scenarios()
    GT_ex, _, _, _ = bus.skim_and_load(B, S["existing"])
    share, cal = bus.fixed_route_shares(B, S["existing"])
    asc_cal = bus.calibrate_asc(B, GT_ex, bus.P["fare"], share)
    asc, pen = bus.quality_scheme(asc_cal)
    P_ref = bus.probs_modes(B, bus.skims(B, S["existing"], pen), asc, bus.P["fare"])
    ref = bus.evaluate(B, S["existing"], asc, P_ref, "existing", share, pen)
    bus.P["fare"] = fare
    r = bus.evaluate(B, S["otp_no_lrt"], asc, P_ref, f"otp_no_lrt_{fare:g}baht", share, pen)
    r.pop("flow", None); ref.pop("flow", None)
    r["fare"] = fare
    r["vs_existing_15baht"] = {
        "delay_saved_pcu_h_peak": round(ref["delay_pcu_h_peak"] - r["delay_pcu_h_peak"], 1),
        "pcu_trips_removed_peak": round(r["pcu_trips_removed_peak"] - ref["pcu_trips_removed_peak"], 1),
        "pcu_km_removed_peak": ref["pcu_km_peak"] - r["pcu_km_peak"],
        "riders_day": r["riders_day"]}
    out = ROOT / f"data/bus_otp_no_lrt_{fare:g}baht.json"
    out.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(out.name, r["vs_existing_15baht"], "demand", r.get("riders_demand_day"), "fleet", r["fleet"])


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
