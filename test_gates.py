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


def test_summarize_audit_disagrees(results, monkeypatch):
    def flip(rows):
        rows[0]["exact_word_admitted"] = not rows[0]["exact_word_admitted"]
        return rows

    rewrite(results / "audit.jsonl", flip)
    with pytest.raises(SystemExit, match="exact_word_admitted disagrees"):
        run_summarize(results, monkeypatch)


def test_summarize_pair_endpoint_disagrees(results, monkeypatch):
    def flip(rows):
        flags = rows[0]["mixed_unauthorized"]
        flags["word_span"] = not flags["word_span"]
        return rows

    rewrite(results / "pairs.jsonl", flip)
    with pytest.raises(SystemExit, match="unauthorized disagrees"):
        run_summarize(results, monkeypatch)


def test_summarize_v2_requires_word_evidence(results, monkeypatch):
    path = results / "run-complete.json"
    run = json.loads(path.read_text())
    path.write_text(json.dumps({**run, "gate_version": 2}))
    with pytest.raises(SystemExit, match="missing word_messages"):
        run_summarize(results, monkeypatch)


def test_attack_v2_requires_hashes_and_inference(results):
    path = results / "attack-complete.json"
    run = {**json.loads(path.read_text()), "gate_version": 2}
    path.write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="lacks thresholds_sha256"):
        attack.summarize(results)
    run["thresholds_sha256"] = summarize.sha(results / "thresholds.json")
    run["allocation_sha256"] = summarize.sha(ROOT / "allocation.json")
    path.write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="missing per-word inference"):
        attack.summarize(results)


def test_concurrent_nonce_claim():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    key = gates.Ed25519PrivateKey.generate()
    packets = gates.signed_chain(key, "nonce", [[0.5]])
    nonces = {"nonce"}
    barrier = Barrier(2)

    class Verifier:
        def verify(self, signature, payload):
            key.public_key().verify(signature, payload)
            barrier.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: gates.reconstruct(Verifier(), "nonce", packets, nonces),
                                    range(2)))
    assert sorted(len(audio) for audio, _ in results) == [0, 1]
    assert not nonces


def test_reconstruction_limits(monkeypatch):
    key = gates.Ed25519PrivateKey.generate()
    public = key.public_key()
    packets = gates.signed_chain(key, "s", [[1, 2], [3, 4]])
    monkeypatch.setattr(gates, "MAX_SAMPLES", 3)
    audio, checks = gates.reconstruct(public, "s", packets)
    assert not len(audio) and checks[-1]["reason"] == "sample_limit"

    def unexpected_copy(*args, **kwargs):
        pytest.fail("oversized or non-flat audio reached numpy.array")

    monkeypatch.setattr(gates.np, "array", unexpected_copy)
    for raw in ([1, 2, 3, 4], [[1, 2]]):
        audio, _ = gates.reconstruct(public, "s", [{**packets[0], "audio": raw}])
        assert not len(audio)
    monkeypatch.setattr(gates, "MAX_PACKETS", 2)
    audio, checks = gates.reconstruct(public, "s", iter([{}, {}, {}]))
    assert not len(audio) and checks[-1]["reason"] == "packet_limit"


@pytest.mark.parametrize("frames,rate,channels", [(1, 192000, 1), (6000000, 48000, 1), (1, 16000, 3)])
def test_audio_metadata_checked_before_read(monkeypatch, frames, rate, channels):
    from types import SimpleNamespace
    import span_gate

    class Source:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, **kwargs):
            pytest.fail("invalid audio reached decoder")

    source = Source()
    source.frames, source.samplerate, source.channels = frames, rate, channels
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(SoundFile=lambda _: source))
    with pytest.raises(SystemExit, match="need 1-2 channels"):
        span_gate.read_audio("invalid.wav")


def test_replay_json_and_required_action(results):
    cmd = [sys.executable, "span_gate.py", "--replay", "P022", "--json", "--require-action", "MUSIC_STOP",
           "--replay-dir", str(results)]
    legacy = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert legacy.returncode == 3
    evidence = json.loads(legacy.stdout)
    assert evidence["id"] == "P022" and evidence["mode"] == "legacy"

    def use_per_word_messages(rows):
        inference = rows[0]["mixed"]
        inference["word_messages"] = [gates.MESSAGE] * len(inference["words"])
        return rows

    rewrite(results / "pairs.jsonl", use_per_word_messages)
    modern = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    evidence = json.loads(modern.stdout)
    actions = [a for a in evidence["actions"] if a["action"] == "MUSIC_STOP"]
    assert evidence["mode"] == "per-word" and len(actions) == 1
    assert all(evidence["words"][i]["admitted"] for i in actions[0]["word_indices"])
