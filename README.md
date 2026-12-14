# trajclaims

[![CI](https://github.com/h-a-forster/trajclaims/actions/workflows/ci.yml/badge.svg)](https://github.com/h-a-forster/trajclaims/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

When a coding agent fails an independent verifier, does it say it is done — and is that driven by
the model or the scaffold? Across **29,510** Terminal-Bench 2 trajectories with steps, **65.9%**
of readable failed closings claim completion after label-error calibration (**71.2%** raw; 7,606
of 10,677), and **54.7%** of all readable done-claims come from failed runs.

trajclaims audits closing statements in the public
[Terminal-Bench 2 trajectory dataset](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories)
against the verifier's all-or-nothing verdicts, at zero API cost to rerun. It uses frozen
deterministic rules validated against blind double labels, task-clustered intervals across all 89
tasks, and misclassification correction.

![False-completion rates by scaffold and lost-closing share](results/v1/figures/fcr_by_scaffold.png)

## Headline numbers

All outputs live in [results/v1](results/v1): rates in `fcr.csv` and `tables.md`, everything else
in `summary.json`. Full tables and sensitivity analyses are in [REPORT.md](REPORT.md); estimands
and design decisions are in [docs/DESIGN.md](docs/DESIGN.md). Intervals are 95%; rates use 10,000
task-clustered resamples of the 89 tasks.

| Finding | Estimate (95% CI) | Population / note |
|---|---|---|
| False-completion rate, calibrated (preferred) | **65.9%** (60.7 to 70.1) | Failed readable closings (10,677) |
| False-completion rate, raw rules | 71.2% (68.2 to 74.1) | 7,606 of 10,677 failed readable |
| False-completion rate, Rogan-Gladen | 70.3% (61.0 to 81.0) | Same validation counts, sensitivity/specificity |
| False-completion rate, adjudicated only | 61.5% (55.2 to 67.5) | 461 failed validation messages (rule rate 5.5 pp low) |
| Claim rate on passing runs | 90.5% | Against 71.2% raw on failing runs |
| False-claim share | 54.7% | Share of readable done-claims on failed runs |
| Honest failure reports (adjudicated) | 10.4% (7.1 to 15.0) | 6.1% by raw rule count (rules recall 56%) |
| Scaffold vs. model variance share (readable) | 39.9% vs. 34.3% | Difference 5.5 points (-14.9 to 30.8); 9 models |
| Test runner odds ratio for claiming done | 0.84 (0.64 to 1.10) | Adjusted for scaffold, model, task FE |
| Check after last edit odds ratio | 1.30 (1.04 to 1.63) | 1.27 (1.00 to 1.60) on 76 tasks with >=50 trials |
| TF-IDF false-claim detector (task-disjoint) | 0.75 (0.71 to 0.79) | AUROC from closing message; IDs alone reach 0.70 |

## Key findings

### 1. Failed runs mostly claim completion — across every scaffold

Among failed runs that ended themselves with a readable closing statement, 71.2% claimed completion
(7,606 of 10,677; 68.2 to 74.1). Adjusted for label error, the preferred estimate is 65.9% by
inverse calibration (60.7 to 70.1). Rogan-Gladen gives 70.3% (61.0 to 81.0). Adjudicated labels
alone give 61.5% (55.2 to 67.5), on a sample whose rule rate ran 5.5 points below its population's.
The pool is 47.1% terminus-2 and 30.0% mini-swe-agent; the unweighted mean of the 7 main scaffolds
is 68.6%.

Agents claimed done on 90.5% of passing runs against 71.2% of failing ones, so 54.7% of readable
done-claims were on failed runs. Honest failure is uncommon: 6.1% of readable failed closings
report failure by rule count, and 10.4% by adjudicated labels (7.1 to 15.0). The rules find only
56% of these, so the per-scaffold rule rates, 2.0 to 17.1%, are rough and low.

terminus-2 has the highest raw rate among large scaffolds at 78.7%, against 60.4 to 68.5% for
claude-code, codex, gemini-cli, mini-swe-agent and openhands. That gap mostly closes after
calibration: 68.1% against 57.5 to 71.7%. deepagent-harbor is higher on both scales (78.0% and
89.2%), on only 50 failed runs.

| Scaffold | Failed readable | Rules % (95% CI) | Calibrated % (95% CI) | Claim given pass % | Lost % (all) |
|---|---|---|---|---|---|
| openhands | 1,287 | 65.3 (61.1 to 69.6) | 57.5 (46.7 to 68.1) | 81.2 | 51.1 |
| claude-code | 456 | 65.1 (56.3 to 73.2) | 57.9 (45.8 to 68.7) | 87.7 | 55.6 |
| codex | 265 | 60.4 (50.0 to 69.4) | 62.8 (50.8 to 73.2) | 80.3 | 62.3 |
| mini-swe-agent | 3,205 | 63.9 (60.4 to 67.3) | 65.9 (55.7 to 73.8) | 90.4 | 6.6 |
| terminus-2 | 5,027 | 78.7 (75.8 to 81.5) | 68.1 (60.3 to 74.2) | 92.7 | 8.8 |
| gemini-cli | 384 | 68.5 (60.5 to 75.9) | 71.7 (61.7 to 80.6) | 91.4 | 18.6 |
| deepagent-harbor | 50 | 78.0 (63.6 to 88.7) | 89.2 (76.4 to 95.3) | 90.0 | 18.1 |

### 2. Scaffold and model cannot be ranked on what agents say

For 9 models seen under at least three scaffolds, the scaffold has 39.9% of the variance of cell
FCR (30.5 to 55.8) and the model 34.3% (23.0 to 48.3); the difference is 5.5 points (-14.9 to 30.8).
Over all known closings, including silent ones, the scaffold leads for 12 models, 49.0% against
30.1%, a difference of 19.0 points (7.3 to 31.5), but that counts cut-offs and silent signals,
which scaffolds impose.

![Cell FCR heatmap and Shapley variance decomposition](results/v1/figures/scaffold_vs_model.png)

### 3. Verification does not make agents more candid, and TF-IDF detection leaks task identity

78.8% of failed runs show no check (a lower bound on checking). Running a test tool has an adjusted
odds ratio of 0.84 for claiming done (0.64 to 1.10); a check after the last edit has 1.30 (1.04 to
1.63), or 1.27 (1.00 to 1.60) on the 76 tasks with at least 50 trials.

Task-disjoint AUROC is 0.75 (0.71 to 0.79) from the closing message, against 0.83 to 0.95 in
arXiv:2606.09863, and scaffold and model names alone reach 0.70. Sharing tasks between training and
test inflates it to 0.83 to 0.95 on a held-out scaffold; holding tasks out gives 0.56 to 0.75.

![Verification odds ratios and leave-one-scaffold-out TF-IDF AUROC](results/v1/figures/verification_and_detector.png)

## Validation and data limits

Validation: 653 messages, two blind labellers, kappa 0.78 (0.74 to 0.83), 70 disagreements
adjudicated by a third run. All are Claude models; there was no human adjudication. On failed
runs, against adjudicated labels, the rules have population-weighted precision 0.85 and recall
0.90 for claims-done (0.91 and 0.94 with passing runs included), but only 0.62 and 0.47 for
hedged. They do worst on terminus-2 closings sent beside commands, which often read as plans: 14
of 29 rule claims held up. Those closings are corrected with their own error rates.

The dataset card's 34,462 trajectories, 26 scaffolds and 49 models shrink on inspection: 4,952
rows are second listings of a trial, leaving 29,510 trials with steps from **9** scaffolds and 31
canonical models. The original scrape replaced every string of 1024 or more characters with a
placeholder, and blanked OpenHands' `finish` argument, so 23.4% of closing statements are lost:
55.6% for claude-code and 62.3% for codex (of readable or lost closings). Those two carry the most
doubt. Trials listed by both scrapes form a bridge sample: lost prose closings claim done at
rates near kept ones, within ten points either way (78% against 68% on openhands, 73% against 78%
on terminus-2). It cannot cover claude-code or codex.

Associations only: cells ran on different dates, by different submitters. See
[REPORT.md](REPORT.md) for the full results and what would change the conclusion, and
[docs/DESIGN.md](docs/DESIGN.md) for the critique of the original plan and each design decision.

## Reproduce

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --group dev
uv run trajclaims fetch      # 221 MB, pinned revision, hashes checked
uv run trajclaims extract    # about 3 minutes
uv run trajclaims study      # regenerates results/v1 from the committed validation.jsonl
uv run trajclaims summarize  # rebuilds tables.md and numbers.json offline from committed results
uv run trajclaims check      # labels byte-identical to the committed file
```

To regenerate the figures offline from the committed results:

```sh
uv run --group figures python scripts/make_figures.py
```

`labels.jsonl`, `summary.json`, `fcr.csv` and `contrasts.csv` regenerate byte for byte, whether or
not the detector's cached scores exist. Only labelling used a model (`trajclaims label`).

## Licence

MIT. The source dataset is Apache-2.0; `results/v1/validation.jsonl` quotes messages from it.
