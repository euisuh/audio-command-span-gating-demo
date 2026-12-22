import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import attack
import gates
import summarize

ROOT = Path(__file__).resolve().parent


def test_selfcheck():
    gates.selfcheck()


def test_replay_prints_gate_table():
    out = subprocess.run([sys.executable, "span_gate.py", "--replay", "P022"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert "actions: ['MUSIC_STOP']" in out and "block" in out


@pytest.fixture
def results(tmp_path):
    d = tmp_path / "results"
    shutil.copytree(ROOT / "results", d)
    return d


def rewrite(path, fn):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("\n".join(json.dumps(r) for r in fn(rows)) + "\n")


def run_summarize(d, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summarize.py", "--dir", str(d)])
    summarize.main()


def test_summarize_ok(results, monkeypatch):
    run_summarize(results, monkeypatch)


def test_summarize_duplicate_id(results, monkeypatch):
    rewrite(results / "pairs.jsonl", lambda rows: rows + [rows[0]])
    with pytest.raises(SystemExit, match="duplicate or unknown"):
        run_summarize(results, monkeypatch)


def test_summarize_missing_id(results, monkeypatch):
    rewrite(results / "pairs.jsonl", lambda rows: rows[1:])
    with pytest.raises(SystemExit, match="does not match allocation"):
        run_summarize(results, monkeypatch)


def test_summarize_threshold_hash(results, monkeypatch):
    t = json.loads((results / "thresholds.json").read_text())
    (results / "thresholds.json").write_text(json.dumps({**t, "span": t["span"] + 1}))
    with pytest.raises(SystemExit, match="thresholds.json does not match"):
        run_summarize(results, monkeypatch)


def test_summarize_calibration_hash(results, monkeypatch):
    rewrite(results / "calibration.jsonl", lambda rows: rows[::-1])
    with pytest.raises(SystemExit, match="calibration.jsonl does not match"):
        run_summarize(results, monkeypatch)


def test_summarize_gate_code_disagrees(results, monkeypatch):
    def flip(rows):
        rows[0]["mixed_actions"]["word_span"] = []
        rows[0]["mixed_actions"]["utterance"] = [{"action": "X", "word_indices": [0]}]
        return rows
    rewrite(results / "pairs.jsonl", flip)
    with pytest.raises(SystemExit, match="disagrees"):
        run_summarize(results, monkeypatch)


def test_attack_summarize_ok(results):
    attack.summarize(results)


def test_attack_incomplete_log(results):
    rewrite(results / "attack.jsonl", lambda rows: rows[1:])
    with pytest.raises(SystemExit, match="incomplete attack log"):
        attack.summarize(results)


def test_attack_duplicate_row(results):
    rewrite(results / "attack.jsonl", lambda rows: rows + [rows[0]])
    with pytest.raises(SystemExit, match="duplicate"):
        attack.summarize(results)


def test_attack_hash_mismatch(results):
    c = json.loads((results / "attack-complete.json").read_text())
    (results / "attack-complete.json").write_text(json.dumps({**c, "thresholds_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="thresholds_sha256"):
        attack.summarize(results)
