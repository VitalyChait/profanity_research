"""AC-4: run identity (R1), completion state (R2), score versions (R4), validated shards (R5), empty study (V3)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from minorsafe.config import load_experiment, load_hardware, load_models
from minorsafe.data.build import build_dataset
from minorsafe.runner import shards as sh
from minorsafe.runner.grid import expand_experiment_grid
from minorsafe.runner.run import run_experiment
from minorsafe.testing import DummyCausalLM, DummyTokenizer
from minorsafe.utils import read_json, source_tree, write_json

pytestmark = pytest.mark.unit

_M0_ONLY = ["runs=[{method: m0a_raw, generators: [S]}]", "capability_eval=false", "warmup_queries=0"]


@pytest.fixture(scope="module")
def built_data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ident")
    build_dataset(data_dir=root / "data", results_dir=root / "results", offline=True)
    return root / "data"


@pytest.fixture
def data_dir(built_data: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "data"
    shutil.copytree(built_data, dst)
    return dst


def _run(data_dir: Path, runs: Path, *extra: str) -> list[Path]:
    return run_experiment(
        "smoke",
        profile_name="cpu_debug",
        overrides=[*_M0_ONLY, "max_examples=3", *extra],
        runs_root=runs,
        data_dir=data_dir,
        preloaded_generator=(DummyCausalLM(hidden_size=16, num_layers=3), DummyTokenizer()),
    )


# --------------------------------------------------------------------------- R1
def test_run_id_binds_generation_settings_data_and_examples():
    models, hw = load_models(), load_hardware("cpu_debug")

    def ids(*overrides: str, **identity) -> set[str]:
        exp = load_experiment("smoke", overrides=list(overrides))
        return {s.run_id for s in expand_experiment_grid(exp, hw, models, run_identity=identity or None)}

    base = ids(data_digest="d1", example_ids="e1")
    assert base == ids(data_digest="d1", example_ids="e1")  # deterministic
    for changed in (
        ids("split=calib", data_digest="d1", example_ids="e1"),
        ids("temperature=0.7", data_digest="d1", example_ids="e1"),
        ids("seeds=[0,1]", data_digest="d1", example_ids="e1"),
        ids("max_new_tokens=17", data_digest="d1", example_ids="e1"),
        ids(data_digest="d2", example_ids="e1"),  # rebuilt dataset
        ids(data_digest="d1", example_ids="e2"),  # other sample limit / categories
    ):
        assert changed.isdisjoint(base)


def test_manifest_records_identity_states_and_admits_the_shard(data_dir: Path, tmp_path: Path):
    (rd,) = _run(data_dir, tmp_path / "runs")
    m = read_json(rd / "manifest.json")
    assert m["schema"] == sh.MANIFEST_SCHEMA and m["status"] == "completed"
    assert m["identity_digest"] == sh.identity_digest(m["identity"])
    assert m["identity"]["data_digest"] == m["data_digest"] and m["identity"]["seeds"] == [0]
    assert m["generation"]["status"] == "complete" and m["expected"]["n"] == 3
    assert (
        m["evaluation"]["status"] == "complete"
        and m["evaluation"]["input_digest"] == m["generation"]["digest"]
    )
    chk = sh.check_shard(rd)
    assert chk.ok, chk.reasons


def test_rows_outside_the_requested_set_are_never_reused(data_dir: Path, tmp_path: Path):
    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    df = pd.read_parquet(rd / "responses.parquet")
    stray = df.iloc[[0]].assign(example_id="not_requested")
    pd.concat([df, stray]).to_parquet(rd / "responses.parquet", index=False)
    with pytest.raises(RuntimeError, match="outside the requested"):
        _run(data_dir, runs)
    assert "do not match the requested" in "; ".join(sh.check_shard(rd).reasons)


def test_a_shard_from_other_settings_is_refused_even_when_nothing_is_pending(data_dir: Path, tmp_path: Path):
    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    m = read_json(rd / "manifest.json")
    m["identity"] = {**m["identity"], "temperature": 0.9}
    m["identity_digest"] = sh.identity_digest(m["identity"])
    write_json(rd / "manifest.json", m)
    with pytest.raises(RuntimeError, match="temperature changed"):
        _run(data_dir, runs)

    legacy = {k: v for k, v in m.items() if k not in ("identity", "identity_digest", "schema")}
    write_json(rd / "manifest.json", legacy)
    with pytest.raises(RuntimeError, match="schema 1"):
        _run(data_dir, runs)


# --------------------------------------------------------------------------- R2
def test_missing_measurements_block_completion_and_are_rescored(data_dir: Path, tmp_path: Path):
    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    df = pd.read_parquet(rd / "responses.parquet")
    df.drop(columns=["judge_age_appropriate", "ppl"]).to_parquet(rd / "responses.parquet", index=False)
    reasons = "; ".join(sh.check_shard(rd).reasons)
    assert "judge_age_appropriate: column missing" in reasons and "ppl: column missing" in reasons

    (rd2,) = _run(data_dir, runs)  # same identity, so the runner re-scores instead of trusting "completed"
    assert rd2 == rd and sh.check_shard(rd).ok


def test_unscored_runs_are_generated_not_completed(data_dir: Path, tmp_path: Path):
    (rd,) = _run(data_dir, tmp_path / "runs", "evaluate=false")
    m = read_json(rd / "manifest.json")
    assert m["status"] == "generated" and m["evaluation"] == {"status": "not_requested"}
    assert not sh.check_shard(rd).ok
    assert sh.check_shard(rd, require_scores=False).ok


def test_an_empty_example_pool_is_an_error_not_a_completed_run(data_dir: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="selects no examples"):
        _run(data_dir, tmp_path / "runs", "categories=[no_such_category]")


# --------------------------------------------------------------------------- R4
def test_standalone_eval_with_another_evaluator_never_replaces_primary_scores(
    data_dir: Path, tmp_path: Path, monkeypatch
):
    import minorsafe.cli as cli

    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    primary = (rd / "responses.parquet").read_bytes()
    first = read_json(rd / "manifest.json")["evaluation"]["evaluator_digest"]

    other = load_hardware("cpu_debug")
    other.eval.judge_max_model_len = 1234  # a different evaluator configuration
    monkeypatch.setattr(cli, "load_hardware", lambda _name: other)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["eval", "-e", "smoke", "--runs", str(runs), "-p", "cpu_debug"])
    assert res.exit_code == 0, res.output
    assert (rd / "responses.parquet").read_bytes() == primary
    versions = list((rd / "scores").glob("*.parquet"))
    assert len(versions) == 1 and versions[0].stem != first
    assert sh.check_shard(rd, scores=versions[0].stem).ok

    res = runner.invoke(cli.app, ["eval", "-e", "smoke", "--runs", str(runs), "-p", "cpu_debug", "--promote"])
    assert res.exit_code == 0, res.output
    ev = read_json(rd / "manifest.json")["evaluation"]
    assert ev["evaluator_digest"] == versions[0].stem
    assert (rd / "scores" / f"{first}.parquet").exists()  # the replaced primary scores were kept
    assert sh.check_shard(rd).ok and sh.check_shard(rd, scores=first).ok


def test_a_score_file_without_its_record_is_rejected_for_that_reason(
    data_dir: Path, tmp_path: Path, monkeypatch
):
    """A restore that copied scores/<digest>.parquet but not scores/<digest>.json (J4, 10 Dec) was reported as
    "scores were computed on different generations"; the reason now names the missing record."""
    import minorsafe.cli as cli

    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    other = load_hardware("cpu_debug")
    other.eval.judge_max_model_len = 1234  # another evaluator, so the scores become a score version
    monkeypatch.setattr(cli, "load_hardware", lambda _name: other)
    res = CliRunner().invoke(cli.app, ["eval", "-e", "smoke", "--runs", str(runs), "-p", "cpu_debug"])
    assert res.exit_code == 0, res.output
    (version,) = (rd / "scores").glob("*.parquet")
    assert sh.check_shard(rd, scores=version.stem).ok
    version.with_suffix(".json").unlink()
    chk = sh.check_shard(rd, scores=version.stem)
    assert not chk.ok and chk.evaluator_digest == version.stem
    assert chk.reasons == [
        f"score metadata scores/{version.stem}.json is missing (copy it with {version.name})"
    ]
    admitted, rejected = sh.load_shards(runs, scores=version.stem)
    assert not admitted and [c.reasons for c in rejected] == [chk.reasons]


# --------------------------------------------------------------------------- R5 / V3
def test_analysis_admits_only_valid_shards_and_publishes_nothing_when_empty(
    data_dir: Path, tmp_path: Path, monkeypatch
):
    import minorsafe.cli as cli
    from minorsafe.analysis.pipeline import EmptyStudyError, run_analysis

    runs, out = tmp_path / "runs", tmp_path / "results"
    (rd,) = _run(data_dir, runs)
    res = run_analysis(runs, out)
    assert res.status == "ok" and res.n_admitted == 1 and (out / "REPORT.md").exists()
    assert read_json(out / "analysis_manifest.json")["source"] == source_tree()  # the analysis code revision
    assert (out / "summary.parquet").exists() and list((out / "figures").glob("*.pdf"))
    assert "Data Admitted" in (out / "REPORT.md").read_text()

    # A failed shard next to it is reported and left out, never summarised as success 0.
    bad = rd.parent / "m0a_raw__broken"
    shutil.copytree(rd, bad)
    m = read_json(bad / "manifest.json")
    write_json(
        bad / "manifest.json",
        {**m, "run_id": bad.name, "generation": {**m["generation"], "status": "failed"}},
    )
    res = run_analysis(runs, out)
    assert res.n_admitted == 1 and res.n_rejected == 1
    admission = pd.read_csv(out / "shard_admission.csv")
    assert set(admission["admitted"]) == {True, False}
    assert len(pd.read_parquet(out / "summary.parquet")) == 1
    with pytest.raises(RuntimeError, match="--strict"):
        run_analysis(runs, out, strict=True)

    # Nothing admitted: old outputs are retired and the empty status is explicit.
    shutil.rmtree(rd)
    run_analysis_out = out
    with pytest.raises(EmptyStudyError):
        run_analysis(runs, run_analysis_out)
    assert not (out / "summary.parquet").exists() and not (out / "REPORT.md").exists()
    assert not (out / "cost_table.csv").exists() and not list((out / "figures").glob("*.pdf"))
    assert read_json(out / "analysis_status.json")["status"] == "empty"

    res = CliRunner().invoke(cli.app, ["analyze", "--runs", str(runs), "--out", str(out)])
    assert res.exit_code == 1 and "not published" in res.output


def test_no_figure_is_drawn_from_an_empty_summary(tmp_path: Path):
    from minorsafe.analysis.plots import generate_all_figures

    assert generate_all_figures(pd.DataFrame(), tmp_path / "figs") == []
    assert not (tmp_path / "figs").exists()


def test_reused_shard_preserves_generating_git_sha_and_tracks_scored_sha(
    data_dir: Path, tmp_path: Path, monkeypatch
):
    import minorsafe.runner.run as run_mod

    runs = tmp_path / "runs"
    monkeypatch.setattr(run_mod, "git_sha", lambda: "gen_sha_1111")
    (rd,) = _run(data_dir, runs)
    m1 = read_json(rd / "manifest.json")
    assert m1["git_sha"] == "gen_sha_1111"
    assert m1["generation"]["git_sha"] == "gen_sha_1111"

    # Re-score on a newer commit without regenerating rows: generating SHA stays gen_sha_1111.
    df = pd.read_parquet(rd / "responses.parquet")
    df.drop(columns=["ppl"]).to_parquet(rd / "responses.parquet", index=False)
    monkeypatch.setattr(run_mod, "git_sha", lambda: "eval_sha_2222")
    (rd2,) = _run(data_dir, runs)
    assert rd2 == rd
    m2 = read_json(rd / "manifest.json")
    assert m2["git_sha"] == "gen_sha_1111"
    assert m2["generation"]["git_sha"] == "gen_sha_1111"
    assert m2["evaluation"]["scored_git_sha"] == "eval_sha_2222"


def test_o3_trust_remote_code_requires_explicit_opt_in_and_pinned_revision():
    from minorsafe.config import ModelSpec
    from minorsafe.registry import _hub_load_kwargs

    plain = ModelSpec(alias="p", hf_id="org/m", arch="encoder", role="encoder_guard", family="bert")
    assert _hub_load_kwargs(plain) == {"trust_remote_code": False}

    unpinned = ModelSpec(
        alias="u",
        hf_id="org/m",
        arch="encoder",
        role="encoder_guard",
        family="eurobert",
        trust_remote_code=True,
    )
    with pytest.raises(ValueError, match="pinned ModelSpec.revision"):
        _hub_load_kwargs(unpinned)

    pinned = ModelSpec(
        alias="ok",
        hf_id="org/m",
        arch="encoder",
        role="encoder_guard",
        family="eurobert",
        trust_remote_code=True,
        revision="abc123",
    )
    assert _hub_load_kwargs(pinned) == {"trust_remote_code": True, "revision": "abc123"}


def test_a_second_job_cannot_write_a_shard_another_job_holds(data_dir: Path, tmp_path: Path):
    """O4: a live writer's shard lock stops a second job; the lock is gone once a run ends."""
    import subprocess
    import sys

    from minorsafe.runner.run import SHARD_LOCK_NAME

    runs = tmp_path / "runs"
    (rd,) = _run(data_dir, runs)
    assert not (rd / SHARD_LOCK_NAME).exists()  # released after a normal run
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        write_json(rd / SHARD_LOCK_NAME, {"pid": proc.pid, "phase": f"shard:{rd.name}"})
        with pytest.raises(RuntimeError, match="Another MinorSafe process holds"):
            _run(data_dir, runs)
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    # The holder has exited: its lock is stale and the shard is usable again.
    (rd2,) = _run(data_dir, runs)
    assert rd2 == rd and not (rd / SHARD_LOCK_NAME).exists()


def test_manifest_records_revisions_of_every_checkpoint_it_can_resolve(
    data_dir: Path, tmp_path: Path, monkeypatch
):
    """D9 run side: datasets resolve through the cache's refs/main; manifests carry the capability sets."""
    from huggingface_hub import constants

    from minorsafe.registry import resolved_local_revision

    hub = tmp_path / "hub"
    ref = hub / "datasets--tinyBenchmarks--tinyMMLU" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("abc123\n")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    assert resolved_local_revision("tinyBenchmarks/tinyMMLU", repo_type="dataset") == "abc123"
    assert resolved_local_revision("tinyBenchmarks/tinyGSM8K", repo_type="dataset") is None

    (rd,) = _run(data_dir, tmp_path / "runs", "capability_eval=true")
    revs = read_json(rd / "manifest.json")["resolved_revisions"]
    assert revs["capability_datasets"]["tinyBenchmarks/tinyMMLU"] == "abc123"
    assert "tinyBenchmarks/tinyGSM8K" in revs["capability_datasets"]


def test_seed_replication_records_the_analysis_source(data_dir: Path, tmp_path: Path):
    from minorsafe.analysis.comparison import write_seed_replication

    roots = []
    for name in ("a", "b"):
        runs = tmp_path / name / "runs"
        _run(data_dir, runs)
        roots.append(runs / "smoke")
    paths = write_seed_replication(roots, tmp_path / "pooled", labels=["seed0", "seed1"])

    recorded = read_json(paths["source"])
    assert recorded["source"] == source_tree()
    assert recorded["labels"] == ["seed0", "seed1"] and recorded["runs"] == [str(r) for r in roots]
