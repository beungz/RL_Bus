"""Detect early policy collapse in training runs -> one line per run; exit code 2 if any run has collapsed

    py RL_Bus/tools/collapse_watch.py rl_run_b300_cap_shape_s4 [more run folders in data/]

A run has collapsed when, after at least MIN_EP episodes, its last WINDOW episodes (episodes.csv) use on average less
than SHARE of its fleet budget. Calibrated on the route-shape runs of 30 Nov 2026: the collapsed b300 seed-2 run used
16% of its budget by episode 400 and 9% by 800, and never recovered (2-3 routes); healthy runs used 31-50% by episode
400 and 45-74% by 800, rising. Prints COLLAPSED with the numbers; the caller decides what to do (stop and replace).
"""
import csv
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_EP, WINDOW, SHARE = 600, 200, 0.20


def status(folder):
    """collapse status of a run folder from its episodes.csv: (message, collapsed)"""
    f = DATA / folder / "episodes.csv"
    if not f.exists():
        return "no episodes.csv", False
    budget = int(re.search(r"rl_run_b(\d+)", folder).group(1))
    rows = list(csv.DictReader(open(f, newline="")))
    if len(rows) < MIN_EP:
        return f"{len(rows)} episodes (checked from {MIN_EP})", False
    w = rows[-WINDOW:]
    share = sum(int(r["fleet"]) for r in w) / len(w) / budget
    routes = sum(int(r["routes"]) for r in w) / len(w)
    msg = f"{len(rows)} episodes, last {WINDOW}: {share:.0%} of budget, {routes:.1f} routes"
    return msg, share < SHARE


def main():
    """print the collapse status of the runs named on the command line; exit code 2 if any collapsed"""
    bad = False
    for nm in [a for a in sys.argv[1:] if not a.startswith("--")]:
        msg, c = status(nm); bad |= c
        print(f"{nm}: {'COLLAPSED' if c else 'ok'} ({msg})", flush=True)
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
