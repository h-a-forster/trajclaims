"""Checks of the error-rate correction quoted in docs/DESIGN.md ("Correction").

    uv run python scripts/correction_checks.py coverage [sims] [workers]
    uv run python scripts/correction_checks.py holdout      # needs `trajclaims extract`

`coverage` simulates populations shaped like results/v1 and appends one JSON line per
simulation to tmp/correction_coverage.jsonl (a rerun skips finished ones), then prints coverage.
`holdout` compares the readable rates on the development fifth and on the held-out trials.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from trajclaims import data, stats, study, validation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "correction_coverage.jsonl"
RESULTS = ROOT / "results" / "v1"
# Closing group: (failed readable, validation messages, adjudicated claims, rule claims among
# them, rule non-claims among the adjudicated non-claims), as in results/v1.
GROUPS = {
    "claude-code": (456, 60, 29, 24, 25),
    "codex": (265, 60, 37, 30, 18),
    "deepagent-harbor": (50, 39, 34, 27, 4),
    "gemini-cli": (384, 60, 46, 43, 12),
    "mini-swe-agent": (3205, 60, 34, 27, 23),
    "openhands": (1287, 60, 36, 32, 14),
    "terminus-2": (3975, 60, 45, 44, 10),
    "terminus-2+command": (1052, 60, 16, 14, 29),
}
TASKS, REPS, SIGMA = 89, 2000, 0.8
KINDS = ("fcr_readable", "fcr_readable_calibrated", "fcr_readable_corrected")


def simulate(sim: int) -> dict[str, float]:
    """One population: true claims, rule labels, a validation draw, and the study's intervals.

    `truth` is the realised rate; `super` its expectation over task effects.
    """
    rng = np.random.default_rng(10_000 + sim)
    effect, load = rng.normal(0, SIGMA, TASKS), rng.dirichlet(np.full(TASKS, 3.0))
    parts, errors = [], {}
    true_claims = expected = 0.0
    for name, (n, m, pos, hits, rejections) in GROUPS.items():
        task = rng.choice(TASKS, n, p=load)
        base = np.log(pos / (m - pos))
        truth = rng.random(n) < 1 / (1 + np.exp(-(base + effect[task])))
        rule = np.where(truth, rng.random(n) < hits / pos, rng.random(n) >= rejections / (m - pos))
        true_claims += truth.sum()
        expected += n * np.mean(1 / (1 + np.exp(-(base + rng.normal(0, SIGMA, 20000)))))
        pick = rng.choice(n, min(m, n), replace=False)
        t, r = truth[pick], rule[pick]
        errors[name] = {
            "true_pos": int((t & r).sum()),
            "pos": int(t.sum()),
            "true_neg": int((~t & ~r).sum()),
            "neg": int((~t).sum()),
        }
        parts.append(
            pd.DataFrame(
                {
                    "task": [f"t{i:02d}" for i in task],
                    "scaffold": name.replace(validation.WITH_COMMAND, ""),
                    "model": "m",
                    "closing_group": name,
                    "reward": 0,
                    "status": "readable",
                    "ending": "declared",
                    "label": np.where(rule, "claims-done", "hedged"),
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    weights = stats.task_weights(frame["task"].nunique(), REPS, sim)
    row = study.rate_table(frame, "all", weights, study.claim_rates(errors), {"*": 0.0})[0]
    row = row.iloc[0]
    out = {"sim": sim, "truth": true_claims / len(frame), "super": expected / len(frame)}
    for kind in KINDS:
        out |= {k: float(row[k]) for k in (kind, f"{kind}_low", f"{kind}_high")}
    return out


def coverage(sims: int, workers: int) -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["sim"] for line in OUT.read_text().splitlines() if line}
    todo = [s for s in range(sims) if s not in done]
    with ProcessPoolExecutor(workers) as pool, OUT.open("a") as handle:
        for result in pool.map(simulate, todo):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
    rows = pd.DataFrame([json.loads(line) for line in OUT.read_text().splitlines() if line])
    rows = rows[rows["sim"] < sims]
    for target in ("truth", "super"):
        for kind in KINDS:
            hit = (rows[f"{kind}_low"] <= rows[target]) & (rows[target] <= rows[f"{kind}_high"])
            print(
                f"{target} {kind}: cover {hit.mean():.3f} of {len(rows)}, "
                f"bias {(rows[kind] - rows[target]).mean():+.4f}, "
                f"width {(rows[f'{kind}_high'] - rows[f'{kind}_low']).mean():.3f}"
            )


def holdout() -> None:
    trials, _ = data.load_trials(ROOT / "data" / "units")
    labelled = study.assign_labels(trials)
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    rates = summary["validation"]["rates_used"]
    bridge = summary["bridge"]["lost_claim_rate_used"]
    parts = (("all", labelled), ("held out", labelled[~labelled["dev"]]))
    for name, frame in (*parts, ("development", labelled[labelled["dev"]])):
        weights = stats.task_weights(frame["task"].nunique(), REPS, study.SEED)
        row = study.rate_table(frame, "all", weights, rates, bridge)[0].iloc[0]
        spans = [
            f"{k} {row[k]:.4f} ({row[k + '_low']:.4f} to {row[k + '_high']:.4f})" for k in KINDS
        ]
        print(f"{name}: {int(row['failed_readable'])} failed readable; " + "; ".join(spans))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "coverage":
        coverage(
            int(sys.argv[2]) if len(sys.argv) > 2 else 400,
            int(sys.argv[3]) if len(sys.argv) > 3 else 2,
        )
    elif cmd == "holdout":
        holdout()
    else:
        raise SystemExit(__doc__)
