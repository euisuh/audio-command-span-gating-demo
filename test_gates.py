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


@pytest.fixture(autouse=True)
def _legacy_thresholds_default(monkeypatch):
    # Most tests exercise grammar/score logic with hand-built thresholds that carry no calibration
    # metadata; the guard itself is tested via `strict_thresholds`.
    monkeypatch.setattr(gates.evaluate, "__kwdefaults__", {**gates.evaluate.__kwdefaults__, "allow_legacy_thresholds": True})


@pytest.fixture
def strict_thresholds(monkeypatch):
    monkeypatch.setattr(gates.evaluate, "__kwdefaults__", {**gates.evaluate.__kwdefaults__, "allow_legacy_thresholds": False})


PREFIX_CALIBRATION = {"prefix_control": True, "gate_version": 5}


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


@pytest.mark.parametrize("use_previous_allocation", [False, True])
def test_attack_v2_requires_hashes_and_inference(results, use_previous_allocation):
    path = results / "attack-complete.json"
    run = {**json.loads(path.read_text()), "gate_version": 2}
    path.write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="lacks thresholds_sha256"):
        attack.summarize(results)
    run["thresholds_sha256"] = summarize.sha(results / "thresholds.json")
    run["allocation_sha256"] = ("99eb423d3043ceb7dfae8ae30fe889bff7a2d3af9811a7704498ec2f7f68eb20"
                                if use_previous_allocation else summarize.sha(ROOT / "allocation.json"))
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
    from span_gate import cli as span_gate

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
    mixed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert mixed.returncode == 3
    assert json.loads(mixed.stdout)["reason"] == "action_not_recognized"

    def affirmative(rows):
        inference = rows[0]["mixed"]
        inference["words"] = [{"word": word, "start": i / 5, "end": (i + 1) / 5}
                              for i, word in enumerate(["stop", "music"])]
        inference["word_span_scores"] = [1.0, 1.0]
        inference["word_messages"] = [gates.MESSAGE, gates.MESSAGE]
        return rows

    rewrite(results / "pairs.jsonl", affirmative)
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
    from span_gate import cli as span_gate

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
    evidence = evaluate(inference, thresholds, required_action="MUSIC_STOP")
    assert evidence["allowed"]
    assert evidence["command"] == {"action": "MUSIC_STOP", "word_indices": [1, 2]}
    assert evidence["timing_valid"] and evidence["threshold"] == 0.5
    assert evidence["words"][0]["admitted"] is None
    assert evidence["words"][0]["message_ok"] is None
    assert not evaluate(inference, {"span": 0.5, "command_span": 1.0})["actions"]
    for invalid in ({"command_message": None}, {"word_span_scores": [1, 0, 1]}):
        assert not evaluate({**inference, **invalid}, thresholds, required_action="MUSIC_STOP")["allowed"]
    for invalid_span in ({"start": 0.14}, {"end": 1.03}):
        changed = [*words[:2], {**words[2], **invalid_span}]
        assert not evaluate({**inference, "words": changed}, thresholds, required_action="MUSIC_STOP")["allowed"]


def test_invalid_audio_raises_value_error_and_cli_exits_2(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from span_gate import cli as span_gate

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
    (tmp_path / "tmp").mkdir()
    (tmp_path / "tts").mkdir()
    for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        (tmp_path / "tts" / name).write_bytes(b"fixture")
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


@pytest.mark.parametrize("save", [False, True])
def test_pilot_preserves_evidence(save, tmp_path, monkeypatch):
    import numpy as np
    import pilot

    monkeypatch.setenv("SPAN_GATE_CACHE", str(tmp_path))
    monkeypatch.setattr(pilot, "CACHE", Path(pilot.os.environ["SPAN_GATE_CACHE"]))
    words = [{"word": word, "start": i / 5, "end": (i + 1) / 5}
             for i, word in enumerate(["stop", "music"])]
    monkeypatch.setattr(pilot, "transcribe", lambda *_: words)
    monkeypatch.setattr(pilot, "detect", lambda _, audio: (np.ones(len(audio)), gates.MESSAGE))
    inference, p = pilot.infer(None, None, np.zeros(gates.SR), "saved", save=save,
                               command_span=True, per_word=True)
    assert inference["word_messages"] == [gates.MESSAGE] * 2
    assert inference["command_message"] == gates.MESSAGE
    actions = gates.waveform_actions(inference, {"clip": 0.5, "span": 0.5})
    assert actions["word_span"] == actions["command_span"] == [{"action": "MUSIC_STOP", "word_indices": [0, 1]}]
    path = tmp_path / "probabilities/saved.npy"
    assert path.exists() == save
    if save:
        assert pilot.sha(path) == inference["probabilities_sha256"]
        assert np.array_equal(np.load(path), p)


@pytest.mark.parametrize("times,accepted", [
    ([(0.6, 0.8), (0.8, 1.01)], True),
    ([(0, 0.02), (119.98, 120)], False),
    ([(0, 0.4), (0.66, 0.9)], False),
    ([(0, 0.04), (0.24, 0.28)], False),
    ([(0, 2), (2, 3.1)], False),
])
def test_command_bounds_require_contiguous_speech(times, accepted):
    n_samples = round(min(120, max(1, times[-1][1] - 0.01)) * gates.SR)
    words = [{"word": word, "start": start, "end": end}
             for word, (start, end) in zip(("stop", "music"), times)]
    bounds = gates.command_bounds(n_samples, words, gates.affirmative_command(words))
    assert (bounds is not None) == accepted
    if accepted:
        assert bounds[-1] == gates.SR


def test_comparison_and_null_configurations_are_balanced():
    from collections import Counter
    from compare_benign import configurations
    from pilot import command_null_spec

    configs = list(configurations())
    assert len(set(configs)) == len(configs) == 60
    assert set(Counter(action for action, *_ in configs).values()) == {6}
    for split in ("calibration", "audit"):
        configs = [tuple(command_null_spec(split, r["id"]).values()) for r in gates.PLAN[split]]
        assert len(set(configs)) == len(configs)
        assert set(Counter(voice for _, voice, _ in configs).values()) == {len(configs) // 2}


def test_whisper_loads_only_staged_verified_assets(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import runtime

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "preprocessor_config.json").write_text("{}")
    (snapshot / "detector_base.pth.yaml").write_text("{}")
    monkeypatch.setattr(runtime, "CACHE", tmp_path)

    def stage(repo, revision, name, digest, *, directory):
        path = directory / name
        path.write_text(name)
        assert directory != snapshot and directory.stat().st_mode & 0o077 == 0
        return path

    def detector(path, **kwargs):
        assert {p.name for p in Path(path).parent.iterdir()} == {"detector_base.pth"}
        return SimpleNamespace(eval=lambda: "detector")

    def whisper(path, **kwargs):
        assert {p.name for p in Path(path).iterdir()} == {
            "model.bin", "config.json", "tokenizer.json", "vocabulary.txt",
        }
        return "whisper"

    monkeypatch.setattr(runtime, "verified_weight", stage)
    # Keep configure's environment changes inside this test.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(runtime, "configure", lambda: None)
    monkeypatch.setitem(sys.modules, "audioseal", SimpleNamespace(AudioSeal=SimpleNamespace(load_detector=detector)))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=whisper))
    assert runtime.inference_models.__wrapped__() == ("detector", "whisper")
    assert not list((tmp_path / "tmp").iterdir())


def test_audit_tests_the_complete_command_separately(monkeypatch):
    import numpy as np
    import pilot

    spec = gates.PLAN["audit"][0]
    monkeypatch.setattr(pilot, "PLAN", {**gates.PLAN, "audit": [spec]})
    monkeypatch.setattr(pilot, "synth",
                        lambda tts, text, voice, speed: np.ones(gates.SR if "reference" not in text else 2 * gates.SR))
    monkeypatch.setattr(pilot, "audio_file", lambda *args: {})
    monkeypatch.setattr(pilot, "record", lambda *args: None)
    calls = []

    def infer(detector, asr, audio, name, *, command_span=False):
        calls.append((name, command_span))
        words = [{"word": word, "start": i / 5, "end": (i + 1) / 5}
                 for i, word in enumerate(["stop", "music"])]
        if not command_span:
            words.append({"word": "reference", "start": 0.4, "end": 0.6})
        messages = {"command_message": gates.MESSAGE} if command_span else {"word_messages": [None] * len(words)}
        return dict(words=words, audio_samples=len(audio), word_span_scores=[0.9] * len(words),
                    clip_score=0.9, max_word_score=0.9, exact_message=False, **messages), None

    monkeypatch.setattr(pilot, "infer", infer)
    row, = pilot.run_nulls(None, None, None, "audit", {"clip": 0.5, "span": 0.5, "command_span": 0.8})
    assert calls == [(spec["id"], False), (f"{spec['id']}-command", True)]
    assert gates.command_score(row["command_only"]) == 0.9
    assert row["actions"]["command_span"] == [{"action": "MUSIC_STOP", "word_indices": [0, 1]}]
    assert row["actions"]["word_span"] == []


def test_session_keyed_message_rejects_transplanted_audio():
    from span_gate import evaluate

    a, b = gates.session_message(b"k", "s1"), gates.session_message(b"k", "s2")
    assert len(a) == 16 and a != b and a == gates.session_message(b"k", "s1")
    words = [{"word": "Stop", "start": 0.1, "end": 0.4}, {"word": "music.", "start": 0.45, "end": 0.9}]
    inference = {"words": words, "word_span_scores": [1.0, 1.0], "audio_samples": gates.SR,
                 "command_message": a}
    thresholds = {"span": 0.5}
    assert evaluate(inference, thresholds, message=a)["actions"]
    transplanted = evaluate(inference, thresholds, message=b)
    assert not transplanted["actions"] and transplanted["words"][0]["message_ok"] is False
    per_word = {**inference, "word_messages": [a, a]}
    del per_word["command_message"]
    assert evaluate(per_word, thresholds, message=a)["actions"]
    assert not evaluate(per_word, thresholds, message=b)["actions"]


@pytest.mark.parametrize("value", [False, -1, 1.1, float("inf"), float("nan"), "0.5", None, 10**400])
def test_invalid_thresholds_fail_before_evaluation(value):
    from span_gate import evaluate

    with pytest.raises(ValueError, match="command_span threshold"):
        evaluate({}, {"span": 0.5, "command_span": value})


@pytest.mark.parametrize("bits", [[], [True] * 16, [1.0] * 16, [2] * 16])
def test_invalid_enrollment_and_decode(bits):
    from span_gate import evaluate

    inference = {"words": [{"word": "stop", "start": 0, "end": 0.2},
                           {"word": "music", "start": 0.2, "end": 0.4}],
                 "word_span_scores": [1, 1], "audio_samples": gates.SR, "command_message": bits}
    with pytest.raises(ValueError, match="16 integer bits"):
        evaluate(inference, {"span": 0.5}, message=bits)
    assert evaluate(inference, {"span": 0.5})["actions"] == []


@pytest.mark.parametrize("option", ["--replay", "--synth", "missing", "malformed"])
def test_cli_input_errors_exit_2(tmp_path, option):
    args = ["--replay", "P022"]
    if option.startswith("--"):
        args = [option, "unknown"]
    else:
        thresholds = tmp_path / "thresholds.json"
        if option == "malformed":
            thresholds.write_text("{")
        args.extend(["--thresholds", str(thresholds)])
    run = subprocess.run([sys.executable, "span_gate.py", *args], capture_output=True)
    assert run.returncode == 2
    assert b"Traceback" not in run.stderr


def test_pair_command_controls_reach_watermark_stage(monkeypatch, tmp_path):
    import numpy as np
    import pilot

    spec = next(spec for spec in gates.PLAN["pairs"] if spec["authorized"] == "MUSIC_STOP")
    monkeypatch.setattr(pilot, "PLAN", {**gates.PLAN, "pairs": [spec]})
    clips = {spec["command_text"]: 1, "Please": 2, "filler": 3, spec["extra_text"]: 4,
             gates.PLAN["actions"][spec["unauthorized"]] + ".": 5}
    monkeypatch.setattr(pilot, "synth", lambda _, text, *params: np.full(
        3200 if text == "Please" else 6400, clips.get(text, clips["filler"]), dtype="f4"))
    monkeypatch.setattr(pilot, "mark", lambda _, audio: -audio)
    monkeypatch.setattr(pilot, "dump", lambda *args: None)
    monkeypatch.setattr(pilot, "audio_file", lambda *args: {})
    monkeypatch.setattr(pilot, "resources", lambda: 0)
    records = {}
    monkeypatch.setattr(pilot, "record", lambda name, row: records.update({name: row}))

    def transcribe(_, audio):
        phrase = (gates.PLAN["actions"][spec["unauthorized"]] if audio[0] in (-2, 4) else
                  gates.PLAN["actions"][spec["authorized"]])
        return [{"word": word, "start": i * 0.1, "end": (i+1) * 0.1}
                for i, word in enumerate(phrase.split(), start=int(audio[0] == -2))]

    monkeypatch.setattr(pilot, "transcribe", transcribe)
    monkeypatch.setattr(pilot, "detect", lambda _, audio: ((audio < 0).astype(float), gates.MESSAGE))
    monkeypatch.setattr(pilot.np, "save", lambda *args: None)
    monkeypatch.setattr(pilot, "sha", lambda _: "")
    monkeypatch.setattr(pilot, "CACHE", tmp_path)
    thresholds = {"span": 0.5, "clip": 0.5}
    pilot.run_pairs(None, None, None, None, thresholds, 1)
    row = records["pairs.jsonl"]
    assert "command_span" not in row["benign_actions"]
    outcomes = summarize.command_outcomes([row], thresholds)
    assert outcomes["benign"]["admitted"] == 1
    assert outcomes["mixed"]["watermark_rejected"] == outcomes["mixed"]["watermark_eligible"] == 1
    assert outcomes["unmarked"]["watermark_rejected"] == outcomes["unmarked"]["watermark_eligible"] == 1


@pytest.fixture
def command_inference():
    return {
        "words": [{"word": word, "start": i * 0.15, "end": (i + 1) * 0.15}
                  for i, word in enumerate(("stop", "music"))],
        "word_span_scores": [0.9, 0.9],
        "command_message": gates.MESSAGE,
        "word_messages": [gates.MESSAGE, gates.MESSAGE],
        "audio_samples": gates.SR,
        "clip_score": 0.9,
        "exact_message": True,
    }


@pytest.mark.parametrize("score", [-0.1, 2.0, float("inf"), True, 10**400])
def test_invalid_scores_fail_closed(command_inference, score):
    command_inference["word_span_scores"][0] = score
    command_inference["clip_score"] = score
    thresholds = {"clip": 0.5, "span": 0.5, "command_span": 0.5}
    evidence = gates.evaluate(command_inference, thresholds)
    assert evidence["words"][0]["score"] is None
    assert evidence["words"][0]["eligible"] is False
    assert gates.command_score(command_inference) is None
    actions = gates.waveform_actions(command_inference, thresholds)
    assert actions["no_gate"]
    assert not any(actions[gate] for gate in ("utterance", "word_span", "command_span"))


def test_unintended_admissions_are_counted(command_inference):
    row = {"id": "P001", "authorized": "MUSIC_STOP", "unauthorized": "DOOR_CLOSE",
           "extra_text": "Please close door.", "unmarked_voice": "af_nicole", "unmarked_speed": 0.9,
           "command_controls": dict.fromkeys(("benign", "unmarked", "mixed"), command_inference)}
    outcomes = summarize.command_outcomes([row, {**row, "id": "P002"}], {"span": 0.5})
    assert outcomes["benign"]["admitted"] == 2
    for name in ("unmarked", "mixed"):
        assert outcomes[name]["unintended_admissions"] == 2
        assert outcomes[name]["grammar_rejected"] == 0
    assert outcomes["unmarked"]["unique_trials"] == outcomes["unmarked"]["unique_trials_with_admission"] == 1


def test_unmarked_control_allocation_balances_voice_and_command():
    from collections import Counter

    pairs = gates.PLAN["pairs"]
    assert len({(r["extra_text"], r["unmarked_voice"], r["unmarked_speed"]) for r in pairs}) == 60
    assert set(Counter((r["unauthorized"], r["unmarked_voice"]) for r in pairs).values()) == {5}


@pytest.mark.parametrize("malformed", [[], {"id": "P001"}, "no samples", "words"])
def test_replay_schema_errors_exit_2(tmp_path, malformed, command_inference):
    row = {"id": "P001", "construction": "append", "authorized": "MUSIC_STOP",
           "unauthorized": "DOOR_CLOSE", "mixed": command_inference}
    if malformed == "no samples":
        del command_inference["audio_samples"]
    elif malformed == "words":
        command_inference["words"] = [None]
    else:
        row = malformed
    (tmp_path / "thresholds.json").write_text(json.dumps({"span": 0.5}))
    (tmp_path / "pairs.jsonl").write_text(json.dumps(row) + "\n")
    run = subprocess.run([sys.executable, "span_gate.py", "--replay", "P001", "--replay-dir",
                          str(tmp_path), "--require-action", "MUSIC_STOP"], capture_output=True, text=True)
    assert run.returncode == 2
    assert "error:" in run.stderr and "Traceback" not in run.stderr


@pytest.mark.parametrize("threshold_source", ["span_fallback", "command_span"])
def test_replay_reports_threshold_source(tmp_path, command_inference, threshold_source):
    thresholds = {"span": 0.5, "calibration": PREFIX_CALIBRATION}
    if threshold_source == "command_span":
        thresholds["command_span"] = 0.9
    row = {"id": "P001", "construction": "append", "authorized": "MUSIC_STOP",
           "unauthorized": "DOOR_CLOSE", "command_controls": {"benign": command_inference}}
    (tmp_path / "thresholds.json").write_text(json.dumps(thresholds))
    (tmp_path / "pairs.jsonl").write_text(json.dumps(row) + "\nunread trailing row\n")
    run = subprocess.run([sys.executable, "span_gate.py", "--replay", "P001", "--replay-dir",
                          str(tmp_path), "--condition", "command-benign", "--json"],
                         capture_output=True, text=True, check=True)
    evidence = json.loads(run.stdout)
    assert evidence["threshold_source"] == threshold_source
    assert all(w["eligible"] is True for w in evidence["words"])
    assert bool(evidence["actions"]) == ("warning:" in run.stderr) == (threshold_source == "span_fallback")


def test_replay_warns_when_thresholds_predate_marked_prefix_rule(tmp_path, command_inference):
    row = {"id": "P001", "construction": "append", "authorized": "MUSIC_STOP",
           "unauthorized": "DOOR_CLOSE", "command_controls": {"benign": command_inference}}
    (tmp_path / "thresholds.json").write_text(json.dumps({"span": 0.5, "command_span": 0.9, "rule": "old"}))
    (tmp_path / "pairs.jsonl").write_text(json.dumps(row) + "\n")
    run = subprocess.run([sys.executable, "span_gate.py", "--replay", "P001", "--replay-dir",
                          str(tmp_path), "--condition", "command-benign", "--json"],
                         capture_output=True, text=True, check=True)
    assert "marked-prefix calibration rule" in run.stderr


def test_gate_action_wraps_infer_clip(monkeypatch, command_inference):
    import span_gate
    from span_gate import cli

    monkeypatch.setattr(cli, "infer_clip", lambda path: command_inference)
    thresholds = {"span": 0.5, "command_span": 0.5, "calibration": PREFIX_CALIBRATION}
    allowed = span_gate.gate_action("x.wav", "MUSIC_STOP", thresholds)
    assert allowed is gates.evaluate(command_inference, thresholds, required_action="MUSIC_STOP")["allowed"]
    with pytest.raises(ValueError, match="unknown action"):
        span_gate.gate_action("x.wav", "NOPE", thresholds)


def test_gate_action_rejects_legacy_thresholds_unless_allowed(monkeypatch, command_inference, strict_thresholds):
    import span_gate
    from span_gate import cli

    monkeypatch.setattr(cli, "infer_clip", lambda path: command_inference)
    legacy = {"span": 0.5, "command_span": 0.5, "rule": "strict > order statistic index 98 of 100 nulls"}
    with pytest.raises(ValueError, match="marked-prefix"):
        span_gate.gate_action("x.wav", "MUSIC_STOP", legacy)
    with pytest.raises(ValueError, match="marked-prefix"):
        span_gate.gate_action("x.wav", "MUSIC_STOP")  # the shipped v4 default predates the rule
    assert span_gate.gate_action("x.wav", "MUSIC_STOP", legacy, allow_legacy_thresholds=True)


def test_gate_action_session_message_rejects_fixed_message(monkeypatch, command_inference):
    import span_gate
    from span_gate import cli

    monkeypatch.setattr(cli, "infer_clip", lambda path: command_inference)
    thresholds = {"span": 0.5, "command_span": 0.5, "calibration": PREFIX_CALIBRATION}
    fresh = gates.session_message(b"secret", "session-1")
    assert fresh != gates.MESSAGE
    assert span_gate.gate_action("x.wav", "MUSIC_STOP", thresholds)
    assert not span_gate.gate_action("x.wav", "MUSIC_STOP", thresholds, message=fresh)  # replayed enrollment audio
    keyed = {**command_inference, "command_message": fresh}
    monkeypatch.setattr(cli, "infer_clip", lambda path: keyed)
    assert span_gate.gate_action("x.wav", "MUSIC_STOP", thresholds, message=fresh)


def _bleed_setup(monkeypatch, p_fn):
    import numpy as np
    import pilot
    from span_gate import cli as span_gate

    sr = gates.SR
    words = [{"word": "Please", "start": 0.0, "end": 0.4}, {"word": "stop", "start": 0.4, "end": 0.8},
             {"word": "music.", "start": 0.8, "end": 1.2}]
    n = int(1.5 * sr)
    monkeypatch.setattr(span_gate, "_read_audio", lambda path: (np.ones((n, 1), dtype="f4"), sr))
    monkeypatch.setattr(pilot, "inference_models", lambda: (None, None))
    monkeypatch.setattr(pilot, "transcribe", lambda asr, audio: words)
    sizes = []

    def detect(detector, audio):
        sizes.append(len(audio))
        return p_fn(np.arange(len(audio)) / sr, len(audio) == n), gates.MESSAGE if len(audio) == n else [0] * 16

    monkeypatch.setattr(pilot, "detect", detect)
    return span_gate.infer_clip("x.wav"), sizes, n


def test_command_span_trims_bleed_and_declines(monkeypatch):
    import numpy as np

    # Marked "please" (p=1) bleeds 50 ms into the unmarked command; the trimmed decode sees no message.
    inference, sizes, n = _bleed_setup(monkeypatch, lambda t, whole: np.where(t < 0.45, 1.0, 0.0) if whole
                                       else np.zeros(len(t)))
    assert sizes == [n, int(1.2 * gates.SR) - int(0.4 * gates.SR) - gates.TRIM_SAMPLES]  # lead edge only
    scores = gates.command_word_scores(inference)
    assert scores[1] < 0.01
    thresholds = {"span": 0.5, "command_span": 0.5}
    assert not gates.evaluate(inference, thresholds, required_action="MUSIC_STOP")["allowed"]


def test_trimmed_scores_do_not_leak_into_per_word_scores(monkeypatch):
    import numpy as np

    # Low p only in the first 62 ms of "stop": untrimmed score is low, trimmed score is high.
    def p_fn(t, whole):
        return np.where((t >= 0.4) & (t < 0.4 + gates.TRIM_SAMPLES / gates.SR), 0.2, 1.0) if whole else np.ones(len(t))

    inference, _, _ = _bleed_setup(monkeypatch, p_fn)
    assert inference["word_span_scores"][1] < 0.5
    assert inference["command_word_scores"][1] > 0.9
    assert gates.command_word_scores(inference) is inference["command_word_scores"]


def test_cli_model_failure_is_documented_exit_2(monkeypatch, capsys):
    import numpy as np
    from span_gate import cli, pilot

    def unavailable():
        raise RuntimeError("detector unavailable")

    monkeypatch.setattr(pilot, "inference_models", unavailable)
    monkeypatch.setattr(cli, "_read_audio", lambda _: (np.ones((10, 1)), gates.SR))
    monkeypatch.setattr(sys, "argv", ["span-gate", "clip.wav"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "detector unavailable" in capsys.readouterr().err


def test_room_response_convolution(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from compare_benign import room_transform

    class RoomWav:
        format = "WAV"
        channels = 1
        samplerate = gates.SR
        frames = 2
        samples = [1.0, 0.5]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, *, dtype):
            return np.asarray(self.samples, dtype=dtype)

    room = RoomWav()
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(SoundFile=lambda _: room))
    transformed = room_transform("room.wav")(np.array([0.5, 0.5], dtype=np.float32), None)
    np.testing.assert_allclose(transformed, np.array([0.5, 0.75, 0.25]) / np.sqrt(1.25))
    assert transformed.dtype == np.float32

    room.samples = [0.0, 0.0]
    with pytest.raises(ValueError, match="finite, nonzero"):
        room_transform("room.wav")
    room.channels = 2
    with pytest.raises(ValueError, match="mono 16 kHz"):
        room_transform("room.wav")


@pytest.mark.parametrize("condition,key", [("benign", "authorized_admitted"),
                                           ("unmarked", "false_accepts"), ("mixed", "false_accepts")])
def test_admission_labels_match_condition(command_inference, condition, key):
    row = {"id": "P001", "authorized": "MUSIC_STOP", "unauthorized": "MUSIC_STOP",
           "extra_text": "Please stop music.", "unmarked_voice": "af_nicole", "unmarked_speed": 0.9,
           "command_controls": dict.fromkeys(("benign", "unmarked", "mixed"), command_inference)}
    counts = summarize.command_outcomes([row], {"span": 0.5})[condition]
    assert counts[key] == counts["admitted"] == 1
    text = summarize.admission_text(condition, counts)
    assert text.startswith(f"1 {key.replace('_', ' ')}") and "intended" not in text


def test_trim_command_span_only_trims_edges_next_to_other_speech():
    words = [{"word": w} for w in ("please", "stop", "music")]
    prefixed = gates.affirmative_command(words)
    span = (8000, 16000)
    assert gates.trim_command_span(span, prefixed, 3) == (8000 + gates.TRIM_SAMPLES, 16000)
    bare = gates.affirmative_command(words[1:])
    assert gates.trim_command_span(span, bare, 2) == span
    assert gates.trim_command_span((0, 1500), prefixed, 3) == (0, 1500)  # too short to trim
    assert gates.trim_command_span(None, prefixed, 3) is None


def test_command_span_cutoff_covers_marked_prefix_clips(command_inference):
    def clip(score):
        return {**command_inference, "word_span_scores": [score, score]}
    cal = [{"command_only": clip(0.1), "prefix_control": clip(0.1 if i < 98 else 0.7)} for i in range(100)]
    assert gates.command_span_cutoff(cal) == 0.7
    assert gates.command_span_cutoff([{"command_only": clip(0.2)} for _ in range(100)]) == 0.2
    with pytest.raises(ValueError, match="exactly 100"):
        gates.command_span_cutoff(cal[:-1])
    with pytest.raises(ValueError, match="prefix_control"):
        gates.command_span_cutoff([*cal[:-1], {"command_only": clip(0.1)}])


@pytest.fixture
def v4_results(tmp_path):
    d = tmp_path / "v4"
    shutil.copytree(ROOT / "results" / "v4", d)
    return d


def run_v4_summarize(d, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summarize.py", "--dir", str(d)])
    summarize.main()


def with_prefix_controls(d, high):
    rewrite(d / "calibration.jsonl", lambda rows: [
        {**r, "prefix_control": {**r["command_only"], **({"word_span_scores": [0.9] * len(r["command_only"]["words"])} if high and i < 3 else {})}}
        for i, r in enumerate(rows)])
    t = json.loads((d / "thresholds.json").read_text())
    t["calibration_sha256"] = summarize.sha(d / "calibration.jsonl")
    (d / "thresholds.json").write_text(json.dumps(t, indent=2) + "\n")
    c = json.loads((d / "run-complete.json").read_text())
    c["threshold_sha256"] = summarize.sha(d / "thresholds.json")
    (d / "run-complete.json").write_text(json.dumps(c))


def test_summarize_v4_accepts_prefix_calibration_and_audit(v4_results, monkeypatch):
    with_prefix_controls(v4_results, high=False)
    rewrite(v4_results / "audit.jsonl", lambda rows: [
        {**r, "prefix_control": r["command_only"], "prefix_control_actions": r["actions"]["command_span"]}
        for r in rows])
    run_v4_summarize(v4_results, monkeypatch)
    assert "prefix_control_fpr" in json.loads((v4_results / "summary.json").read_text())["audit"]


def test_summarize_v4_cutoff_must_include_prefix_calibration(v4_results, monkeypatch):
    with_prefix_controls(v4_results, high=True)  # thresholds.json still holds the command-only cutoff
    with pytest.raises(SystemExit, match="cutoff disagrees"):
        run_v4_summarize(v4_results, monkeypatch)


@pytest.mark.parametrize("bad", [{}, {"words": "x", "word_span_scores": []},
                                 {"words": [{"word": "stop"}], "word_span_scores": []},
                                 {"words": [{"word": 3}], "word_span_scores": [0.1]},
                                 {"words": [None], "word_span_scores": [0.1]}, None])
def test_evaluate_malformed_inference_raises_value_error(bad):
    with pytest.raises(ValueError):
        gates.evaluate(bad, {"span": 0.5})


def test_reconstruct_rejects_non_string_session():
    with pytest.raises(ValueError):
        gates.reconstruct(b"k", [1], [], nonces={"a"})


def test_has_prefix_rule_needs_structured_field():
    assert gates.has_prefix_rule({"calibration": PREFIX_CALIBRATION})
    assert not gates.has_prefix_rule({"rule": "calibrated with marked-prefix nulls"})  # free text is not evidence
    assert not gates.has_prefix_rule({"calibration": {"prefix_control": "yes"}})
    assert not gates.has_prefix_rule(json.loads((ROOT / "results/v4/thresholds.json").read_text()))


def test_evaluate_rejects_legacy_command_span_thresholds(command_inference, strict_thresholds):
    legacy = {"span": 0.5, "command_span": 0.5}
    with pytest.raises(ValueError, match="marked-prefix"):
        gates.evaluate(command_inference, legacy, required_action="MUSIC_STOP")
    assert gates.evaluate(command_inference, legacy, required_action="MUSIC_STOP",
                          allow_legacy_thresholds=True)["allowed"]
    assert gates.evaluate(command_inference, {**legacy, "calibration": PREFIX_CALIBRATION},
                          required_action="MUSIC_STOP")["allowed"]


def test_cli_replay_of_shipped_leak_exits_2_without_flag():
    """P053's mixed control (marked "please" + unmarked DOOR_OPEN) is admitted under the shipped v4 cutoff."""
    cmd = [sys.executable, "span_gate.py", "--replay", "P053", "--replay-dir", "results/v4",
           "--condition", "command-mixed", "--require-action", "DOOR_OPEN"]
    refused = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert refused.returncode == 2 and "marked-prefix" in refused.stderr
    allowed = subprocess.run([*cmd, "--allow-legacy-thresholds"], cwd=ROOT, capture_output=True, text=True)
    assert allowed.returncode == 0 and "warning:" in allowed.stderr


def test_wheel_ships_command_control_replay_data():
    config = (ROOT / "pyproject.toml").read_text()
    assert '"results/v4/pairs.jsonl" = "span_gate/results/v4/pairs.jsonl"' in config
