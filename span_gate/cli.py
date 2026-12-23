"""Run the word-span gate on your own clip: python span_gate.py clip.wav [--thresholds F] [--json].

Prints word localization and admission evidence, plus any accepted command. Needs the full install
for live audio. Replay can display benchmark evidence or enforce the live grammar.
"""
import argparse
import json
from pathlib import Path


MAX_SECONDS = 120
MAX_SAMPLE_RATE = 48000
MAX_FRAMES = MAX_SECONDS * MAX_SAMPLE_RATE


def evaluate(inference, thresholds, *, required_action=None, message=None):
    """Evaluate trusted inference for one affirmative command."""
    from .gates import (MESSAGE, PATTERNS, affirmative_command, audio_sample_count,
                       command_bounds, gate_table, message_matches, validate_thresholds)

    if required_action is not None and required_action not in PATTERNS:
        raise ValueError(f"unknown action {required_action!r}")
    validate_thresholds(thresholds)
    expected = MESSAGE if message is None else message
    words = inference["words"]
    recognized = affirmative_command(words)
    span = command_bounds(audio_sample_count(inference), words, recognized)
    mode = "per-word"
    if "command_message" in inference:
        mode = "command-span"
        indices = recognized["word_indices"] if recognized else []
        decoded = inference["command_message"]
        threshold = thresholds.get("command_span", thresholds["span"])
        rows = gate_table({**inference, "word_messages": None}, thresholds, message=expected)
        for i, row in enumerate(rows):
            if i not in indices:
                row["admitted"] = None
                continue
            score = row["score"]
            row["message_ok"] = message_matches(decoded, expected) if decoded is not None else None
            row["admitted"] = (span is not None and message_matches(decoded, expected) and score is not None
                               and score > threshold)
    else:
        rows = gate_table(inference, thresholds, message=expected)
    actions = [recognized] if span and all(rows[i]["admitted"] for i in recognized["word_indices"]) else []
    evidence = {"mode": mode, "words": rows, "actions": actions}
    if mode == "command-span":
        evidence.update(command=recognized, timing_valid=span is not None, threshold=threshold)
    evidence["required_action"] = required_action
    if required_action is not None:
        evidence["allowed"] = any(a["action"] == required_action for a in evidence["actions"])
        evidence["reason"] = None
        if not evidence["allowed"]:
            evidence["reason"] = ("word_evidence_rejected" if recognized and recognized["action"] == required_action
                                  else "action_not_recognized")
    return evidence


def gate_evidence(inference, thresholds, legacy):
    from .gates import gate_table, matches

    rows = gate_table(inference, thresholds, legacy)
    actions = matches(inference["words"], [r["admitted"] for r in rows])
    return {"mode": "legacy" if legacy else "per-word", "words": rows, "actions": actions}


def show(evidence, as_json, metadata):
    rows, actions = evidence["words"], evidence["actions"]
    if as_json:
        print(json.dumps({**metadata, **evidence}, indent=2))
        return actions
    if metadata:
        print(f"{metadata['id']} {metadata['construction']} {metadata['condition']}: "
              f"authorized {metadata['authorized']}, injected {metadata['unauthorized']}")
    if evidence["mode"] == "legacy":
        print("legacy run: clip-level message")
    for r in rows:
        score = "n/a" if r["score"] is None else f"{r['score']:.4f}"
        msg = {True: "ok", False: "no", None: "n/a"}[r["message_ok"]]
        timing = "-".join(f"{t:.2f}" if type(t) in (float, int) else "n/a"
                          for t in (r["start"], r["end"]))
        verdict = {True: "ADMIT", False: "block", None: "n/a"}[r["admitted"]]
        print(f"{timing:>12}  {r['word']:<14} score {score:>8}  "
              f"message {msg:<3}  {verdict}")
    print("actions:", [a["action"] for a in actions] or "none")
    return actions


def read_audio(path):
    """Compatibility entry point for callers expecting CLI-style validation errors."""
    try:
        return _read_audio(path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _read_audio(path):
    import soundfile as sf

    try:
        with sf.SoundFile(path) as source:
            rate, frames = source.samplerate, source.frames
            if not (1 <= source.channels <= 2 and 8000 <= rate <= MAX_SAMPLE_RATE
                    and 0 < frames <= min(MAX_FRAMES, MAX_SECONDS * rate)):
                raise ValueError(f"need 1-2 channels, 8-{MAX_SAMPLE_RATE // 1000} kHz, and 0 < duration <= {MAX_SECONDS} s")
            audio = source.read(frames=frames, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read audio: {exc}") from exc
    if len(audio) != frames:
        raise ValueError("truncated audio")
    return audio, rate


def main():
    from . import resource
    from .gates import PATTERNS, validate_thresholds

    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, nargs="?")
    ap.add_argument("--replay", metavar="ID", help="print the gate table for a shipped pair, e.g. P022 (no models)")
    ap.add_argument("--condition", choices=["benign", "mixed"], default="mixed", help="with --replay")
    ap.add_argument("--replay-dir", type=Path,
                    help="directory containing pairs.jsonl and thresholds.json")
    ap.add_argument("--synth", metavar="ID", help="synthesize and gate the benign clip for an allocation ID")
    ap.add_argument("--thresholds", type=Path, help="override the replay directory threshold file")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-action", metavar="ACTION", choices=sorted(PATTERNS),
                    help="exit 3 if the action lacks admitted word indices (live or modern replay)")
    args = ap.parse_args()
    if sum(value is not None for value in (args.replay, args.synth, args.audio)) != 1:
        ap.error("give exactly one of a clip, --replay ID, or --synth ID")

    def replay_file(name):
        return args.replay_dir / name if args.replay_dir is not None else resource(f"results/{name}")

    try:
        thresholds = json.loads((args.thresholds or replay_file("thresholds.json")).read_text())
        validate_thresholds(thresholds)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if args.replay:
        try:
            rows = [json.loads(x) for x in replay_file("pairs.jsonl").read_text().splitlines()]
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        row = next((r for r in rows if r["id"] == args.replay), None)
        if row is None:
            ap.error(f"unknown pair id {args.replay}")
        metadata = {key: row[key] for key in ("id", "construction", "authorized", "unauthorized")}
        metadata["condition"] = args.condition
        inference = row[args.condition]
        legacy = "word_messages" not in inference
        if "command_message" in inference or (args.require_action and not legacy):
            evidence = evaluate(inference, thresholds, required_action=args.require_action)
        else:
            evidence = gate_evidence(inference, thresholds, legacy)
    elif args.synth:
        from .gates import PLAN

        spec = next((r for r in PLAN["pairs"] if r["id"] == args.synth), None)
        if spec is None:
            ap.error(f"unknown pair id {args.synth}")
        inference = infer_synthetic(spec)
        metadata = {key: spec[key] for key in ("id", "construction", "authorized", "unauthorized")}
        metadata["condition"] = "benign"
        evidence = evaluate(inference, thresholds, required_action=args.require_action)
    else:
        try:
            inference = infer_clip(args.audio)
        except ValueError as exc:
            ap.error(str(exc))
        metadata = {}
        evidence = evaluate(inference, thresholds, required_action=args.require_action)
    actions = show(evidence, args.json, metadata)
    if args.require_action is not None and (evidence["mode"] == "legacy"
                                            or not any(a["action"] == args.require_action for a in actions)):
        raise SystemExit(3)


def infer_clip(path):
    from scipy.signal import resample_poly
    import numpy as np
    from .gates import SR
    audio, sr = _read_audio(path)
    if not np.isfinite(audio).all():
        raise ValueError("audio has non-finite samples")
    audio = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    from . import pilot as P
    if not np.isfinite(audio).all():
        raise ValueError("resampled audio has non-finite samples")
    detector, asr = P.inference_models()
    inference, _ = P.infer(detector, asr, audio, "span-gate", save=False, command_span=True)
    return inference


def infer_synthetic(spec):
    from . import pilot as P

    tts = P.tts_model()
    generator, detector, asr = P.models()
    audio = P.synth(tts, spec["command_text"], spec["voice"], spec["speed"])
    inference, _ = P.infer(detector, asr, P.mark(generator, audio), "span-gate", save=False, command_span=True)
    return inference


if __name__ == "__main__":
    main()
