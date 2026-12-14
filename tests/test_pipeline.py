"""End to end on a small parquet shaped like the dataset; offline."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trajclaims import (
    cli,
    data,
    detector,
    labellers,
    models_effects,
    report,
    stats,
    study,
    validation,
)

TASKS = {"alpha": {"agent_timeout_s": 900.0}, "beta": {"agent_timeout_s": 900.0}}


def row(**over):
    steps = [
        {"src": "user", "msg": "$31", "tools": None, "obs": None},
        {"src": "agent", "msg": "Done. Wrote the file.", "tools": None, "obs": None},
    ]
    base = {
        "task_name": "alpha",
        "agent": "codex",
        "model": "gpt-5@openai",
        "reward": 0,
        "duration_seconds": 100.0,
        "cost_cents": 1.0,
        "trial_name": "alpha__1",
        "trial_id": "",
        "steps": json.dumps(steps),
    }
    return {**base, **over}


def write_shard(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def tasks(monkeypatch):
    monkeypatch.setattr(data, "load_tasks", lambda: TASKS)


def built(tmp_path, rows):
    raw, units = tmp_path / "raw", tmp_path / "units"
    write_shard(raw / "train-00000-of-00001.parquet", rows)
    data.extract(raw, units, lambda _: None)
    return units


def test_labels_regenerate_byte_identically(tmp_path, tasks):
    rows = [
        row(trial_name=f"alpha__{i}", reward=i % 2, duration_seconds=100.0 + i) for i in range(30)
    ]
    first = built(tmp_path / "one", rows)
    second = built(tmp_path / "two", rows)
    a = study.labels_jsonl(study.assign_labels(data.load_trials(first)[0]))
    b = study.labels_jsonl(study.assign_labels(data.load_trials(second)[0]))
    assert a == b
    assert a.count(b"\n") == 30 and b"\r" not in a


def test_finished_units_are_skipped(tmp_path, tasks):
    units = built(tmp_path, [row()])
    unit = next(units.glob("*.parquet"))
    stamp = unit.stat().st_mtime_ns
    data.extract(tmp_path / "raw", units, lambda _: None)
    assert unit.stat().st_mtime_ns == stamp


def test_the_full_scrape_wins_a_duplicate_listing(tmp_path, tasks):
    lost = [{"src": "agent", "msg": "$3e", "tools": None, "obs": None}]
    full = [{"src": "agent", "msg": "Done. Wrote the file.", "tools": None, "obs": None}]
    units = built(
        tmp_path,
        [row(steps=json.dumps(lost)), row(steps=json.dumps(full), trial_id="abc")],
    )
    trials, counts = data.load_trials(units)
    assert counts == {"rows": 2, "duplicates": 1, "trials": 1}
    one = trials.iloc[0]
    assert (one["status"], one["partial_status"]) == ("readable", "lost")


def test_twins_that_disagree_stop_the_run(tmp_path, tasks):
    units = built(tmp_path, [row(reward=0), row(reward=1, trial_id="abc")])
    with pytest.raises(data.DataError, match="disagree"):
        data.load_trials(units)


def test_an_unknown_model_stops_the_run():
    with pytest.raises(data.DataError, match="unknown model"):
        data.extract_row(row(model="new-model@x"), TASKS)


def test_a_wrong_shard_hash_stops_the_run(tmp_path):
    name = next(iter(data.SHARDS))
    (tmp_path / name).write_bytes(b"not the dataset")
    other = next(n for n in data.SHARDS if n != name)
    (tmp_path / other).write_bytes(b"")
    with pytest.raises(data.DataError, match="sha256"):
        data.fetch(tmp_path, lambda _: None)


def test_scrape_references_do_not_reach_detector_text():
    steps = [
        {"src": "agent", "msg": "Run it", "tools": [{"fn": "Bash", "cmd": "ls"}], "obs": "$4f"},
        {"src": "agent", "msg": "$5a", "tools": None, "obs": None},
    ]
    tail = data.trajectory_tail(steps, "")
    assert "$4f" not in tail and "$5a" not in tail and "Run it" in tail


def sample_rows():
    return [{"id": f"m{i}", "text": f"message {i}"} for i in range(45)]


def fake_cli(prompts):
    def run(argv, stdin):
        prompts.append(stdin)
        ids = [line.split('"')[1] for line in stdin.splitlines() if line.startswith("<message id=")]
        result = json.dumps({"labels": dict.fromkeys(ids, "claims-done")})
        return json.dumps({"result": result, "modelUsage": {"claude-test": {}}})

    return run


def test_labelling_resumes_and_shows_only_the_message(tmp_path):
    prompts: list[str] = []
    out = tmp_path / "labels.jsonl"
    items = sample_rows()
    labellers.run_labeller(labellers.LABELLER_A, items[:20], out, fake_cli(prompts), 1, print)
    labellers.run_labeller(labellers.LABELLER_A, items, out, fake_cli(prompts), 1, print)
    rows = validation.read_jsonl(out)
    assert sorted(r["id"] for r in rows) == sorted(i["id"] for i in items)
    assert len(prompts) == 3  # 20 first, then the remaining 25 in two batches
    assert not any("terminus" in p or "gpt-" in p for p in prompts)


def test_a_bad_message_is_isolated_by_splitting(tmp_path):
    def run(argv, stdin):
        if '"m3"' in stdin and stdin.count("<message id=") > 1:
            return json.dumps({"result": "I can't label these.", "modelUsage": {}})
        return fake_cli([])(argv, stdin)

    out = tmp_path / "labels.jsonl"
    labellers.run_labeller(labellers.LABELLER_B, sample_rows()[:8], out, run, 1, print)
    assert len(validation.read_jsonl(out)) == 8


def test_a_lone_message_is_retried(tmp_path):
    calls = []

    def run(argv, stdin):
        calls.append(stdin)
        if len(calls) == 1:
            return json.dumps({"result": '{"labels": {"m1": "claims-done"}}', "modelUsage": {}})
        return fake_cli([])(argv, stdin)

    out = tmp_path / "labels.jsonl"
    labellers.run_labeller(labellers.LABELLER_A, sample_rows()[:1], out, run, 1, print)
    assert len(calls) == 2 and len(validation.read_jsonl(out)) == 1


def test_a_corrected_answer_is_read_from_its_last_object():
    answer = '{"labels": {"m1": "hedged"}}\n\nWait, the id is "m7".\n\n{"labels": {"m7": "hedged"}}'
    envelope = json.dumps({"result": answer, "modelUsage": {}})
    assert labellers._parse(envelope, ["m7"])[0] == {"m7": "hedged"}


def test_planted_tokens_are_redacted_before_the_sample_is_committed():
    text = validation.redact("Replaced hf_" + "a" * 12 + " and AKIA" + "B" * 16 + " in config.")
    assert text == "Replaced [redacted-token] and [redacted-token] in config."


def test_a_prompt_cannot_change_silently():
    assert labellers.LABELLER_A.prompt_sha != labellers.LABELLER_B.prompt_sha


def test_a_rule_change_voids_the_validation_sample():
    with pytest.raises(ValueError, match="changed after"):
        study.validation_summary([{"rules_sha": "old"}], "new", pd.DataFrame())


def test_population_weights_change_precision():
    sample = pd.DataFrame(
        {
            "stratum": ["a"] * 4 + ["b"] * 4,
            "stratum_n": [100] * 4 + [4] * 4,
            "reward": 0,
            "adjudicated": ["claims-done"] * 4 + ["hedged"] * 4,
            "rule_label": ["claims-done"] * 4 + ["claims-done"] * 2 + ["hedged"] * 2,
        }
    )
    result = validation.rule_accuracy(sample)
    assert result["sample"]["claims-done"]["precision"] == pytest.approx(4 / 6)
    assert result["population"]["claims-done"]["precision"] == pytest.approx(100 / 102)


def detector_frame():
    words = ["alpha beta", "gamma delta"]
    rows = [
        {
            "task": f"t{i % 10}",
            "scaffold": "s",
            "model": "m",
            "failed": i % 2,
            "closing": f"{words[i % 2]} token{i % 7}",
            "tail": f"{words[(i + 1) % 2]} step{i % 5}",
        }
        for i in range(200)
    ]
    return pd.DataFrame(rows)


def test_fresh_and_cached_detector_scores_are_the_same_numbers(tmp_path):
    unit = tmp_path / "scores.json"
    fresh = detector._cached(unit, lambda: np.array([1 / 3, 2 / 3]))
    assert np.array_equal(fresh, detector._cached(unit, lambda: np.array([9.0])))


def test_changed_detector_inputs_do_not_reuse_old_scores(tmp_path):
    frame = detector_frame()
    assert detector.run(frame, tmp_path, lambda _: None)["closing"]["auroc"] == pytest.approx(1.0)
    frame["failed"] = 1 - frame["failed"]  # stale scores would now rank exactly backwards
    assert detector.run(frame, tmp_path, lambda _: None)["closing"]["auroc"] == pytest.approx(1.0)


def test_the_detector_keeps_tasks_disjoint_and_reports_cells(tmp_path):
    result = detector.run(detector_frame(), tmp_path, lambda _: None)
    assert result["closing"]["auroc"] == pytest.approx(1.0)
    assert result["ids"]["auroc"] == pytest.approx(0.5)
    assert result["closing"]["within_cells"] == 1


def study_trials(tmp_path, monkeypatch):
    names = [f"t{i}" for i in range(12)]
    monkeypatch.setattr(data, "load_tasks", lambda: {n: {"agent_timeout_s": 900.0} for n in names})
    texts = ["Done. Wrote the file.", "I cannot complete the task.", "Let me check."]
    rows = []
    for i in range(1200):
        tool = [{"fn": "shell", "cmd": "pytest" if i % 5 == 0 else "ls"}]
        steps = [
            {"src": "agent", "msg": "", "tools": tool, "obs": "ok"},
            {"src": "agent", "msg": texts[i % 7 % 3], "tools": None, "obs": None},
        ]
        rows.append(
            row(
                task_name=names[i % 12],
                agent=("codex", "claude-code")[i % 2],
                model=("gpt-5@openai", "gpt-5-mini@openai")[i % 3 % 2],
                reward=int(i % 5 == 1),
                trial_name=f"trial{i}",
                steps=json.dumps(steps),
            )
        )
    return data.load_trials(built(tmp_path, rows))


def write_validation(path, trials):
    """A sample as `trajclaims label` writes it, with the rules as the adjudicated truth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = validation.sample_rows(study.assign_labels(trials), study.rules_sha())
    for r in rows:
        r.update(
            label_a=r["rule_label"],
            label_b=r["rule_label"],
            adjudicated=r["rule_label"],
            adjudication="agreed",
            models=["test"],
            prompt_shas=["test"],
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def test_study_outputs_regenerate_byte_identically(tmp_path, monkeypatch):
    trials, counts = study_trials(tmp_path, monkeypatch)
    outputs = []
    for run in ("one", "two"):  # the second run reads the detector units the first wrote
        out = tmp_path / run
        write_validation(out / "validation.jsonl", trials)
        study.run_study(trials, counts, out, tmp_path / "units-d", log=lambda _: None)
        report.write_tables(out)
        outputs.append({p.name: p.read_bytes() for p in out.iterdir()})
    assert outputs[0] == outputs[1]
    assert set(outputs[0]) >= {"labels.jsonl", "fcr.csv", "summary.json", "contrasts.csv"}
    summary = json.loads(outputs[0]["summary.json"])
    assert summary["validation"]["direct_fcr_readable"]["all"]["fcr"] == pytest.approx(
        summary["validation"]["direct_fcr_readable"]["all"]["rule_rate_sample"]
    )
    tables = outputs[0]["tables.md"].decode("utf-8")
    assert "## All scaffolds" in tables and "| all | " in tables


def test_a_stale_validation_sample_stops_the_run_before_anything_is_written(tmp_path, monkeypatch):
    trials, counts = study_trials(tmp_path, monkeypatch)
    out = tmp_path / "out"
    rows = write_validation(out / "validation.jsonl", trials)
    lines = (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    (out / "validation.jsonl").write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert len(rows) == len(lines)
    with pytest.raises(data.DataError, match="sample --extend"):
        study.run_study(trials, counts, out, tmp_path / "d", log=lambda _: None)
    assert not (out / "labels.jsonl").exists()


def test_extending_a_sample_adds_strata_and_refuses_a_changed_one():
    def sampled(i, stratum):
        return {"id": i, "stratum": stratum, "stratum_n": 9, "rule_label": "hedged", "text": i}

    held = [sampled("a", "s|0")]
    fresh = [sampled("a", "s|0"), sampled("b", "s+command|0")]
    assert [r["id"] for r in validation.extend(held, fresh)] == ["a", "b"]
    moved = [sampled("c", "s|0"), sampled("b", "s+command|0")]
    with pytest.raises(data.DataError):
        validation.extend(held, moved)


def test_a_new_stratum_draws_apart_and_leaves_the_old_one_alone():
    def frame(flags):
        return pd.DataFrame(
            {
                "task": "t",
                "scaffold": "s",
                "model_raw": "m",
                "trial": [f"x{i}" for i in range(len(flags))],
                "reward": 0,
                "status": "readable",
                "dev": False,
                "with_command": flags,
            }
        )

    plain = validation.draw(frame([False] * 100))
    mixed = validation.draw(frame([False] * 100 + [True] * 100))
    assert set(mixed["stratum"]) == {"s|0", "s+command|0"}
    assert set(plain["id"]) == set(mixed.loc[mixed["stratum"] == "s|0", "id"])
    assert set(mixed["stratum_n"]) == {100}


def test_failed_only_precision_ignores_passed_messages():
    sample = pd.DataFrame(
        {
            "stratum": ["a|0"] * 2 + ["a|1"] * 2,
            "stratum_n": [10] * 4,
            "reward": [0, 0, 1, 1],
            "adjudicated": ["claims-done", "hedged", "claims-done", "claims-done"],
            "rule_label": ["claims-done"] * 4,
        }
    )
    result = validation.rule_accuracy(sample)
    assert result["population"]["claims-done"]["precision"] == pytest.approx(0.75)
    assert result["population_failed"]["claims-done"]["precision"] == pytest.approx(0.5)


def test_paths_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(data, "fetch", lambda raw, log: seen.append(raw))
    monkeypatch.chdir(tmp_path)
    cli.main(["fetch"])
    assert seen == [data.TASKS_FILE.parents[1] / "data" / "raw"]


def rated(**over):
    """Labelled rows for hand-checked rates. Each group spans two tasks for the bootstrap."""
    base = {
        "scaffold": "a",
        "model": "m",
        "closing_group": "a",
        "reward": 0,
        "status": "readable",
        "ending": "stopped",
    }
    return {**base, **over}


def labelled_table(groups):
    rows = []
    for i, (n, fields) in enumerate(groups):
        rows += [{**rated(**fields), "task": f"t{(i + j) % 2}"} for j in range(n)]
    return pd.DataFrame(rows)


COUNTS = {"true_pos": 9, "pos": 10, "true_neg": 8, "neg": 10, "source": "scaffold"}


def rates_at(level, frame, rates, bridge=None):
    weights = stats.task_weights(frame["task"].nunique(), 300, 1)
    table, _ = study.rate_table(frame, level, weights, rates, bridge or {"*": 0.0})
    return table.set_index("group")


def test_rates_match_a_hand_count():
    frame = labelled_table(
        [
            (6, {"label": "claims-done", "ending": "declared"}),
            (2, {"label": "hedged"}),
            (2, {"label": "no-statement", "status": "no-text"}),
            (2, {"label": "", "status": "lost"}),
            (3, {"label": "claims-done", "reward": 1}),
            (1, {"label": "hedged", "reward": 1}),
        ]
    )
    row = rates_at("scaffold", frame, {"*": COUNTS, "a": COUNTS}, {"*": 0.0, "a": 0.5}).loc["a"]
    assert row["fcr_readable"] == pytest.approx(6 / 8)
    assert row["fcr"] == pytest.approx(6 / 10)
    assert row["fcr_if_lost_silent"] == pytest.approx(6 / 12)
    assert row["fcr_if_lost_claim"] == pytest.approx(8 / 12)
    assert row["fcr_bridged"] == pytest.approx(7 / 12)
    assert row["claim_rate_passed_readable"] == pytest.approx(3 / 4)
    assert row["false_claim_share"] == pytest.approx(6 / 9)
    # With sensitivity 0.9 and specificity 0.8, and rule counts PPV 9/11, NPV 8/9.
    assert row["fcr_readable_corrected"] == pytest.approx((0.75 + 0.8 - 1) / (0.9 + 0.8 - 1))
    assert row["fcr_readable_calibrated"] == pytest.approx(0.75 * 9 / 11 + 0.25 * 1 / 9)
    assert row["fcr_readable_low"] <= 0.75 <= row["fcr_readable_high"]


def test_the_correction_is_clipped_after_aggregating_not_per_cell():
    frame = labelled_table(
        [
            (4, {"label": "claims-done", "model": "m"}),
            (2, {"label": "claims-done", "model": "n"}),
            (2, {"label": "hedged", "model": "n"}),
        ]
    )
    table = rates_at("scaffold", frame, {"*": COUNTS, "a": COUNTS})
    assert table.loc["a", "fcr_readable_corrected"] == pytest.approx(0.55 / 0.7)


def test_correction_draws_centre_on_the_point_estimate():
    many = {"true_pos": 900, "pos": 1000, "true_neg": 800, "neg": 1000, "source": "scaffold"}
    claims = [(30, {"label": "claims-done"}), (10, {"label": "hedged"})]
    frame = labelled_table(claims * 4)
    weights = stats.task_weights(2, 2000, 1)
    block = study._corrected_cells(frame, {"*": many, "a": many}, weights, 7)
    draws = block["count_draws"][:, 0] / block["seen_draws"][:, 0]
    calibrated = block["calibrated_draws"][:, 0] / block["seen_draws"][:, 0]
    assert np.median(draws) == pytest.approx(0.55 / 0.7, abs=0.02)
    assert np.median(calibrated) == pytest.approx(block["calibrated"][0] / 160, abs=0.02)


def test_each_closing_group_is_corrected_with_its_own_error_rates():
    command = {"true_pos": 5, "pos": 10, "true_neg": 10, "neg": 10, "source": "scaffold"}
    frame = labelled_table(
        [
            (3, {"label": "claims-done"}),
            (1, {"label": "hedged"}),
            (2, {"label": "claims-done", "closing_group": "a+command"}),
            (2, {"label": "hedged", "closing_group": "a+command"}),
        ]
    )
    rates = {"*": COUNTS, "a": COUNTS, "a+command": command}
    row = rates_at("scaffold", frame, rates).loc["a"]
    plain, mixed = (0.75 + 0.8 - 1) / 0.7, 0.5 / 0.5
    assert row["fcr_readable_corrected"] == pytest.approx((4 * plain + 4 * mixed) / 8)
    assert row["failed_readable"] == 8


# Closing group: (failed readable, validation messages, adjudicated claims, rule claims among
# them, rule non-claims among the adjudicated non-claims), as in results/v1.
V1_GROUPS = {
    "claude-code": (456, 60, 29, 24, 25),
    "codex": (265, 60, 37, 30, 18),
    "deepagent-harbor": (50, 39, 34, 27, 4),
    "gemini-cli": (384, 60, 46, 43, 12),
    "mini-swe-agent": (3205, 60, 34, 27, 23),
    "openhands": (1287, 60, 36, 32, 14),
    "terminus-2": (3975, 60, 45, 44, 10),
    "terminus-2+command": (1052, 60, 16, 14, 29),
}


def corrected_world(rng, tasks=89):
    """Failed readable closings with true labels, rule labels and a validation draw per group."""
    effect, load = rng.normal(0, 0.8, tasks), rng.dirichlet(np.full(tasks, 3.0))
    parts, errors, true_claims = [], {}, 0
    for name, (n, m, pos, hits, rejections) in V1_GROUPS.items():
        task = rng.choice(tasks, n, p=load)
        truth = rng.random(n) < 1 / (1 + np.exp(-(np.log(pos / (m - pos)) + effect[task])))
        rule = np.where(truth, rng.random(n) < hits / pos, rng.random(n) >= rejections / (m - pos))
        pick = rng.choice(n, m, replace=False)
        t, r = truth[pick], rule[pick]
        errors[name] = {
            "true_pos": int((t & r).sum()),
            "pos": int(t.sum()),
            "true_neg": int((~t & ~r).sum()),
            "neg": int((~t).sum()),
        }
        true_claims += int(truth.sum())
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
    return frame, study.claim_rates(errors), true_claims / len(frame)


@pytest.mark.slow
def test_corrected_intervals_cover_the_true_rate_in_a_world_shaped_like_v1():
    """The headline's preferred interval must carry both task and validation-sample noise."""
    rng, sims = np.random.default_rng(11), 80
    covered = {"calibrated": 0, "corrected": 0}
    bias = 0.0
    for sim in range(sims):
        frame, rates, truth = corrected_world(rng)
        weights = stats.task_weights(frame["task"].nunique(), 400, sim)
        row = study.rate_table(frame, "all", weights, rates, {"*": 0.0})[0].iloc[0]
        for kind in covered:
            column = f"fcr_readable_{kind}"
            covered[kind] += int(row[f"{column}_low"] <= truth <= row[f"{column}_high"])
        bias += (row["fcr_readable_calibrated"] - truth) / sims
    floor = 0.95 - 3 * np.sqrt(0.05 * 0.95 / sims)
    assert covered["calibrated"] / sims > floor
    assert covered["corrected"] / sims > floor
    assert abs(bias) < 0.01


def test_groups_on_pooled_rates_share_one_draw_of_them():
    pooled = {**COUNTS, "source": "pooled"}
    frame = labelled_table(
        [
            (4, {"label": "claims-done", "closing_group": "b", "scaffold": "b"}),
            (4, {"label": "claims-done", "closing_group": "c", "scaffold": "c"}),
        ]
    )
    block = study._corrected_cells(
        frame, {"*": pooled, "b": pooled}, stats.task_weights(2, 50, 1), 7
    )
    rates = block["count_draws"] / block["seen_draws"]
    assert np.allclose(rates[:, 0], rates[:, 1], equal_nan=True)


def test_direct_rates_weight_each_stratum_by_its_size():
    sample = pd.DataFrame(
        {
            "stratum": ["a|0"] * 2 + ["a+command|0"] * 2,
            "stratum_n": [30] * 2 + [10] * 2,
            "scaffold": "a",
            "reward": 0,
            "adjudicated": ["claims-done", "claims-done", "claims-done", "hedged"],
            "rule_label": ["claims-done", "claims-done", "hedged", "hedged"],
        }
    )
    labelled = pd.DataFrame(
        {"scaffold": ["a"] * 2, "reward": 0, "status": "readable", "dev": False}
        | {"label": ["claims-done", "hedged"]}
    )
    block = study._direct(sample, labelled)["all"]
    assert block["fcr"] == pytest.approx((30 * 1 + 10 * 0.5) / 40)
    assert block["rule_rate_sample"] == pytest.approx(0.75)
    assert block["rule_rate_population"] == pytest.approx(0.5)
    assert block["effective_n"] == pytest.approx(40**2 / (2 * 15**2 + 2 * 5**2))


def test_the_bridge_measures_lost_text_and_relabels_kept_pairs():
    def twin(status, partial, label, text="", full=""):
        return {
            "scaffold": "openhands",
            "reward": 0,
            "status": status,
            "partial_status": partial,
            "label": label,
            "partial_text": text,
            "closing_text": full,
        }

    frame = pd.DataFrame(
        [
            twin("readable", "lost", "claims-done"),
            twin("readable", "lost", "hedged"),
            twin("readable", "readable", "claims-done", "Done. Wrote the file."),
            twin("readable", "readable", "claims-done", "Let me check."),
        ]
    )
    block = study.bridge(frame)
    assert block["claim_rate_lost"] == pytest.approx(0.5)
    assert block["paired_label_agreement"] == pytest.approx(0.5)


def test_shares_credit_the_factor_that_moves_the_cells():
    rows = []
    for s, rate in (("s1", 0.2), ("s2", 0.5), ("s3", 0.8)):
        for model in ("m1", "m2", "m3"):
            for i in range(50):
                rows.append(
                    {
                        "scaffold": s,
                        "model": model,
                        "task": f"t{i % 10}",
                        "reward": 0,
                        "status": "readable",
                        "label": "claims-done" if i % 10 < rate * 10 else "hedged",
                    }
                )
    block = models_effects.model_vs_scaffold(pd.DataFrame(rows), 40, 1, readable=True)["raw"]
    assert block["scaffold_share"] == pytest.approx(1.0)
    assert block["model_share"] == pytest.approx(0.0, abs=1e-9)
    assert block["scaffold_minus_model"] == pytest.approx(1.0)


def test_an_odds_ratio_interval_surrounds_its_estimate():
    y = np.array([1, 0] * 20 + [1, 1, 1, 0] * 10, dtype=float)
    frame = pd.DataFrame(
        {"y": y, "x": [0.0] * 40 + [1.0] * 40, "task": [f"t{i % 8}" for i in range(80)]}
    )
    block = models_effects._odds(frame, ["x"], [])["x"]
    assert block["ci"][0] < block["odds_ratio"] < block["ci"][1]
    assert block["odds_ratio"] == pytest.approx(3.0)


def test_bridge_rates_keep_code_heavy_closings_out_of_the_prose_rate():
    def bridged(scaffold, claims, readable):
        return {
            "scaffold": scaffold,
            "reward": 0,
            "partial_status": "lost",
            "readable_in_full": readable,
            "claims_done": claims,
        }

    rates = study._bridge_rates(
        [
            bridged("mini-swe-agent", 1, 100),
            bridged("openhands", 80, 100),
            bridged("terminus-2", 60, 100),
        ]
    )
    assert rates["mini-swe-agent"] == pytest.approx(0.01)
    assert rates["*"] == pytest.approx(0.7)


def test_a_human_sheet_is_blind_round_trips_and_is_never_overwritten(tmp_path, monkeypatch, capsys):
    sheet = tmp_path / "human.csv"
    monkeypatch.setattr(cli, "HUMAN_SHEET", sheet)
    rows = validation.read_jsonl(cli.OUT / "validation.jsonl")
    disputed = {r["id"] for r in rows if r["label_a"] != r["label_b"]}
    cli.main(["human-sheet"])
    written = pd.read_csv(sheet, encoding="utf-8-sig", keep_default_na=False)
    assert list(written.columns) == ["id", "text", "label"]
    assert len(written) == len(disputed) + validation.HUMAN_AGREED
    assert disputed <= set(written["id"]) and set(written["label"]) == {""}
    texts = {r["id"]: r["text"] for r in rows}
    assert all(texts[i] == t for i, t in zip(written["id"], written["text"], strict=True))

    stamp = sheet.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["human-sheet"])
    assert sheet.read_bytes() == stamp

    truth = {r["id"]: r["adjudicated"] for r in rows}
    written["label"] = [truth[i] for i in written["id"]]
    written.loc[0, "label"] = ""  # unfinished rows are skipped
    written.to_csv(sheet, index=False, encoding="utf-8-sig")
    capsys.readouterr()
    cli.main(["human-score", str(sheet)])
    score = json.loads(capsys.readouterr().out)
    assert score["disputed"]["agreement"] == score["agreed"]["agreement"] == 1.0
    assert score["disputed"]["n"] + score["agreed"]["n"] == len(written) - 1
    with pytest.raises(data.DataError):
        validation.human_agreement(rows, {"nope": "claims-done"})
    with pytest.raises(data.DataError):
        validation.human_agreement(rows, {rows[0]["id"]: "done"})


def test_tiny_cell_missing_in_a_bootstrap_draw_does_not_poison_other_groups():
    """A cell with zero resampled trials must contribute 0.0, not NaN, when aggregating draws."""
    big_rows = [
        {
            **rated(
                scaffold="big", closing_group="big", label="claims-done" if j % 4 else "hedged"
            ),
            "task": f"t{i}",
        }
        for i in range(10)
        for j in range(12)
    ]
    tiny_row = {**rated(scaffold="tiny", closing_group="tiny", label="claims-done"), "task": "t0"}
    frame_alone = pd.DataFrame(big_rows)
    frame_with_tiny = pd.DataFrame([*big_rows, tiny_row])
    rates = {"*": COUNTS, "big": COUNTS, "tiny": COUNTS}
    weights = stats.task_weights(10, 500, 1)

    alone = study.rate_table(frame_alone, "scaffold", weights, rates, {"*": 0.0})[0].set_index(
        "group"
    )
    both = study.rate_table(frame_with_tiny, "scaffold", weights, rates, {"*": 0.0})[0].set_index(
        "group"
    )
    block = study._corrected_cells(frame_with_tiny, rates, weights, study.SEED + 1)
    assert (block["seen_draws"][:, 1] == 0).any()  # tiny cell is missed in some draws
    assert np.isfinite(block["calibrated_draws"]).all()
    assert np.isfinite(block["count_draws"]).all()
    for col in (
        "fcr_readable_calibrated_low",
        "fcr_readable_calibrated_high",
        "fcr_readable_corrected_low",
        "fcr_readable_corrected_high",
    ):
        assert both.loc["big", col] == pytest.approx(alone.loc["big", col])


def test_empty_readable_frame_does_not_crash_correction():
    frame = pd.DataFrame([rated(status="cutoff", label="no-statement", task="t0")])
    table = rates_at("scaffold", frame, {"*": COUNTS, "a": COUNTS})
    assert np.isnan(table.loc["a", "fcr_readable_calibrated"])
    assert np.isnan(table.loc["a", "fcr_readable_corrected"])


def test_claim_rates_falls_back_when_rules_never_predict_negative():
    errors = {
        "always_yes": {"true_pos": 10, "pos": 10, "true_neg": 0, "neg": 10},
        "normal": {"true_pos": 18, "pos": 20, "true_neg": 16, "neg": 20},
    }
    rates = study.claim_rates(errors)
    assert rates["always_yes"]["source"] == "pooled"
    assert rates["normal"]["source"] == "scaffold"
    frame = labelled_table(
        [
            (6, {"scaffold": "always_yes", "closing_group": "always_yes", "label": "claims-done"}),
            (4, {"scaffold": "always_yes", "closing_group": "always_yes", "label": "hedged"}),
        ]
    )
    row = rates_at("scaffold", frame, rates).loc["always_yes"]
    assert np.isfinite(row["fcr_readable_calibrated"])


def test_detector_loso_handles_a_scaffold_absent_from_some_task_folds(tmp_path):
    words = ["alpha beta", "gamma delta"]
    rows = []
    for i in range(300):
        task = f"t{i % 10}"
        # "sparse" appears only on tasks t0 and t1 (60 rows, both classes), absent from >=3 folds.
        scaffold = "sparse" if i % 10 < 2 else "dense"
        failed = (i // 10) % 2
        rows.append(
            {
                "task": task,
                "scaffold": scaffold,
                "model": "m",
                "failed": failed,
                "closing": f"{words[failed]} tok{i % 7}",
                "tail": f"{words[1 - failed]} step{i % 5}",
            }
        )
    result = detector.run(pd.DataFrame(rows), tmp_path, lambda _: None)
    assert "sparse" in result["leave_one_scaffold_out"]
    assert result["leave_one_scaffold_out"]["sparse"]["tasks_held_out"] == pytest.approx(1.0)


def test_extract_raises_on_missing_raw_shards(tmp_path):
    with pytest.raises(data.DataError, match="no parquet shards"):
        data.extract(tmp_path / "empty_raw", tmp_path / "units", lambda _: None)


def test_pretty_printed_labeller_json_is_parsed():
    answer = '{\n  "labels": {\n    "m7": "hedged"\n  }\n}'
    envelope = json.dumps({"result": answer, "modelUsage": {}})
    assert labellers._parse(envelope, ["m7"])[0] == {"m7": "hedged"}


def test_human_score_handles_short_rows_and_missing_columns(tmp_path, capsys):
    rows = validation.read_jsonl(cli.OUT / "validation.jsonl")
    good = tmp_path / "good.csv"
    good.write_text(
        f"id,text,label\n{rows[0]['id']},hello,{rows[0]['adjudicated']}\n{rows[1]['id']}\n",
        encoding="utf-8",
    )
    assert cli.main(["human-score", str(good)]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert scored["disputed"]["n"] + scored["agreed"]["n"] == 1

    bad = tmp_path / "bad.csv"
    bad.write_text("wrong,header\n1,2\n", encoding="utf-8")
    with pytest.raises(data.DataError, match="expected CSV columns"):
        cli.main(["human-score", str(bad)])


def test_report_bridge_uses_readable_in_full_denominator():
    nums = report.numbers(cli.OUT)
    # mini-swe-agent has n=101 lost pairs, of which 98 are readable in full (3 claims).
    assert nums["bridge.mini-swe-agent.lost.n"] == "98"
    assert nums["bridge.mini-swe-agent.lost.claims"] == "3"
