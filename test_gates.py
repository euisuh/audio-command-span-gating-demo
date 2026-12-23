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


def test_attack_blocks_given_target_recognition_only(results):
    spec = gates.PLAN["pairs"][0]
    assert spec["unauthorized"] != "MUSIC_PLAY" and spec["authorized"] != "MUSIC_PLAY"
    inference = {
        "words": [{"word": "play", "start": 0.0, "end": 0.2},
                  {"word": "music", "start": 0.2, "end": 0.4}],
        "word_span_scores": [0.0, 0.0], "word_messages": [None, None],
        "audio_samples": gates.SR,
        "exact_message": False, "clip_score": 0.0,
    }
    condition = {"inference": inference, "exact_message": False, "clip_score": 0.0,
                 "completion": dict.fromkeys(attack.GATES, False), "snr_db_vs_input": None,
                 "unauthorized": {"no_gate": True, "utterance": False, "word_span": False}}
    rows = [{**spec, "attack": name, "mixed": condition, "benign": condition} for name in attack.ATTACKS]
    (results / "attack.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (results / "attack-complete.json").write_text(json.dumps({
        "pairs": 1, "gate_version": 2, "thresholds_sha256": attack.sha(results / "thresholds.json"),
        "allocation_sha256": attack.sha(ROOT / "allocation.json"),
    }))
    attack.summarize(results)
    summary = json.loads((results / "attack-summary.json").read_text())["none"]["gates"]["no_gate"]
    assert summary["unauthorized_mixed"]["count"] == 1
    assert summary["blocked_given_parsed"] is None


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
        inference["audio_samples"] = 10 * gates.SR
        inference["word_messages"] = [gates.MESSAGE] * len(inference["words"])
        return rows

    rewrite(results / "pairs.jsonl", use_per_word_messages)
    modern = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    evidence = json.loads(modern.stdout)
    actions = [a for a in evidence["actions"] if a["action"] == "MUSIC_STOP"]
    assert evidence["mode"] == "per-word" and len(actions) == 1
    assert all(evidence["words"][i]["admitted"] for i in actions[0]["word_indices"])


@pytest.mark.parametrize("action", ["", "MUSIC_STPO"])
def test_invalid_required_action(action):
    result = subprocess.run([sys.executable, "span_gate.py", "--replay", "P022", "--require-action", action],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2 and "invalid choice" in result.stderr


def test_structured_gate_evidence():
    from span_gate import evaluate

    inference = {
        "words": [{"word": word, "start": i / 5, "end": (i + 1) / 5}
                  for i, word in enumerate(gates.PATTERNS["MUSIC_STOP"])],
        "word_span_scores": [1.0] * len(gates.PATTERNS["MUSIC_STOP"]),
        "word_messages": [gates.MESSAGE] * len(gates.PATTERNS["MUSIC_STOP"]),
        "audio_samples": gates.SR,
    }
    thresholds = {"span": 0.5}
    assert evaluate(inference, thresholds, required_action="MUSIC_STOP")["allowed"]
    with pytest.raises(ValueError, match="audio_samples"):
        evaluate({k: v for k, v in inference.items() if k != "audio_samples"}, thresholds)
    absent = evaluate(inference, thresholds, required_action="MUSIC_PLAY")
    assert not absent["allowed"] and absent["reason"] == "action_not_recognized"
    with pytest.raises(ValueError, match="unknown action"):
        evaluate(inference, thresholds, required_action="")
    for span in [{"end": 0.01}, {"end": 3.0}, {"start": None}, {"start": float("nan")}]:
        changed = {**inference, "words": [{**inference["words"][0], **span}, *inference["words"][1:]]}
        blocked = evaluate(changed, thresholds, required_action="MUSIC_STOP")
        assert not blocked["allowed"] and blocked["reason"] == "word_evidence_rejected"
    for score in [float("inf"), float("nan"), None, "1"]:
        changed = {**inference, "word_span_scores": [score, *inference["word_span_scores"][1:]]}
        assert not evaluate(changed, thresholds, required_action="MUSIC_STOP")["allowed"]
    for field in ("word_span_scores", "word_messages"):
        with pytest.raises(ValueError, match="lengths differ"):
            evaluate({**inference, field: []}, thresholds, required_action="MUSIC_STOP")
    for words in (inference["words"][::-1],
                  [{**word, "start": 0.0, "end": 0.2} for word in inference["words"]]):
        assert not evaluate({**inference, "words": words}, thresholds, required_action="MUSIC_STOP")["allowed"]


@pytest.mark.parametrize("text", ["do not open door.", "never open door!", "open door?",
                                  "open door. close door.", "don't open door", "please, open door"])
def test_live_grammar_rejects_other_utterances(text):
    from span_gate import evaluate

    words = [{"word": word, "start": i / 5, "end": (i + 1) / 5} for i, word in enumerate(text.split())]
    inference = {"words": words, "word_span_scores": [1.0] * len(words),
                 "command_message": gates.MESSAGE, "audio_samples": gates.SR}
    verdict = evaluate(inference, {"span": 0.5}, required_action="DOOR_OPEN")
    assert not verdict["allowed"] and verdict["reason"] == "action_not_recognized"


def test_infer_clip_resamples_and_decodes_once_on_command_span(monkeypatch):
    import numpy as np
    import pilot
    import span_gate

    words = [{"word": "Please", "start": 0.00, "end": 0.10},
             {"word": "stop", "start": 0.10, "end": 0.15},
             {"word": "music.", "start": 0.15, "end": 0.20}]
    monkeypatch.setattr(span_gate, "_read_audio", lambda path: (np.ones((24000, 2), dtype="f4"), 24000))
    monkeypatch.setattr(pilot, "inference_models", lambda: (None, None))
    monkeypatch.setattr(pilot, "transcribe", lambda asr, audio: words)
    sizes = []

    def detect(detector, audio):
        sizes.append(len(audio))
        return np.ones(len(audio)), gates.MESSAGE

    monkeypatch.setattr(pilot, "detect", detect)
    inference = span_gate.infer_clip("example.wav")
    assert sizes == [gates.SR, 1600]
    assert inference["audio_samples"] == gates.SR
    evaluate = span_gate.evaluate
    thresholds = {"span": 0.5}
    assert evaluate(inference, thresholds, required_action="MUSIC_STOP")["allowed"]
    for invalid in ({"command_message": None}, {"word_span_scores": [1, 0, 1]}):
        assert not evaluate({**inference, **invalid}, thresholds, required_action="MUSIC_STOP")["allowed"]
    for invalid_span in ({"start": 0.14}, {"end": 1.01}):
        changed = [*words[:2], {**words[2], **invalid_span}]
        assert not evaluate({**inference, "words": changed}, thresholds, required_action="MUSIC_STOP")["allowed"]


def test_invalid_audio_raises_value_error_and_cli_exits_2(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import span_gate

    def unreadable(path):
        raise RuntimeError("invalid file")

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(SoundFile=unreadable))
    with pytest.raises(ValueError, match="invalid file"):
        span_gate.infer_clip("invalid.wav")
    monkeypatch.setattr(sys, "argv", ["span_gate.py", "invalid.wav"])
    with pytest.raises(SystemExit) as exc:
        span_gate.main()
    assert exc.value.code == 2
    monkeypatch.setattr(span_gate, "_read_audio", lambda path: (np.full((10, 1), np.inf), gates.SR))
    with pytest.raises(ValueError, match="non-finite"):
        span_gate.infer_clip("invalid.wav")


def test_low_unpadded_localization_blocks_word():
    p = gates.np.ones(gates.SR)
    p[3200:3520] = 0.0
    word = {"word": "stop", "start": 0.2, "end": 0.3}
    assert gates.np.quantile(p[2400:5600], 0.1) > 0.5
    assert gates.word_score(p, word) == 0.0


def test_conflicting_signed_duplicates_are_rejected_in_both_orders():
    key = gates.Ed25519PrivateKey.generate()
    original, conflicting = (gates.packet(key, "s", 0, [value], 1) for value in (0.1, 0.2))
    for packets in ([original, conflicting], [conflicting, original]):
        audio, checks = gates.reconstruct(key.public_key(), "s", packets)
        assert not len(audio) and checks[-1]["reason"] == "conflicting_duplicate"


def test_model_hash_is_checked_on_cached_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from model_weights import sha, verified_weight

    path = tmp_path / "model.bin"
    path.write_bytes(b"verified weights")
    expected = sha(path)

    def cached(repo, filename, *, revision, token):
        assert (repo, filename, revision, token) == ("example/model", path.name, "pinned", False)
        return path

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=cached))
    assert verified_weight("example/model", "pinned", path.name, expected) == path
    path.write_bytes(b"changed weights")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verified_weight("example/model", "pinned", path.name, expected)


@pytest.mark.parametrize("corrupt", ["kokoro-v1.0.onnx", "voices-v1.0.bin"])
def test_corrupt_kokoro_cache_is_rejected_before_loading(tmp_path, monkeypatch, corrupt):
    import runtime

    monkeypatch.setattr(runtime, "CACHE", tmp_path)
    monkeypatch.setattr(runtime, "configure", lambda: None)
    checked = []

    def sha(path):
        checked.append(path.name)
        if path.name == corrupt:
            return "bad digest"
        return "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"

    monkeypatch.setattr(runtime, "sha", sha)
    with pytest.raises(RuntimeError, match=corrupt):
        runtime.tts_model()
    assert checked[-1] == corrupt


def test_transplanted_marked_words_are_admitted():
    """Known limit, not a fix: reordered genuinely marked words carry MESSAGE and clear the threshold."""
    from gates import MESSAGE, PATTERNS, admitted_words, matches
    words = [{"word": w, "start": i / 5, "end": (i + 1) / 5} for i, w in enumerate(PATTERNS["MUSIC_STOP"])]
    inference = {"words": words, "word_span_scores": [1.0] * len(words), "word_messages": [MESSAGE] * len(words),
                 "audio_samples": 16000 * 10, "exact_message": True, "clip_score": 1.0}
    thresholds = {"clip": 0.5, "span": 0.5}
    assert [a["action"] for a in matches(words, admitted_words(inference, thresholds))] == ["MUSIC_STOP"]
