"""Run the word-span gate on your own clip: python span_gate.py clip.wav [--thresholds F] [--json].

Prints word localization and admission evidence, plus any accepted command. Needs the full install
for live audio. Replay can display benchmark evidence or enforce the live grammar.
"""
import argparse
import json
import sys
from pathlib import Path

from .gates import evaluate as evaluate, has_prefix_rule


MAX_SECONDS = 120
MAX_SAMPLE_RATE = 48000
MAX_FRAMES = MAX_SECONDS * MAX_SAMPLE_RATE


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
    ap.add_argument("--condition",
                    choices=["benign", "mixed", "command-benign", "command-mixed", "command-unmarked"],
                    default="mixed", help="with --replay (command controls require version 4 results)")
    ap.add_argument("--replay-dir", type=Path,
                    help="directory containing pairs.jsonl and thresholds.json")
    ap.add_argument("--synth", metavar="ID", help="synthesize and gate the benign clip for an allocation ID")
    ap.add_argument("--unmarked", action="store_true", help="with --synth: skip the watermark (expect a decline)")
    ap.add_argument("--thresholds", type=Path, help="override the replay directory threshold file")
    ap.add_argument("--prefix-only", action="store_true",
                    help="with --synth: mark only the polite prefix, leave the command unmarked (expect a decline)")
    ap.add_argument("--allow-legacy-thresholds", action="store_true",
                    help="accept thresholds without the marked-prefix calibration rule (they admit a large share "
                         "of marked-please + unmarked-command clips); without it --require-action exits 2")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-action", metavar="ACTION", choices=sorted(PATTERNS),
                    help="exit 3 if the action lacks admitted word indices (live or modern replay)")
    ap.add_argument("--session-id", metavar="ID",
                    help="require the per-session message derived from env SPAN_GATE_SESSION_KEY and this ID "
                         "(live clips only); without it any genuine marked recording is admitted")
    args = ap.parse_args()
    if (args.unmarked or args.prefix_only) and not args.synth:
        ap.error("--unmarked and --prefix-only require --synth")
    if args.unmarked and args.prefix_only:
        ap.error("--unmarked and --prefix-only are mutually exclusive")
    # Inspection-only runs still print evidence for legacy files (with a warning); enforcement does not.
    allow_legacy = args.allow_legacy_thresholds or args.require_action is None
    if sum(value is not None for value in (args.replay, args.synth, args.audio)) != 1:
        ap.error("give exactly one of a clip, --replay ID, or --synth ID")

    def replay_file(name):
        if args.replay_dir is not None:
            return args.replay_dir / name
        # command controls only exist in v4+ results
        return resource(f"results/{'v4/' if args.condition.startswith('command-') else ''}{name}")

    threshold_file = args.thresholds
    if threshold_file is None and not args.replay and args.replay_dir is None:
        calibrated = resource("results/v4/thresholds.json")
        if calibrated.is_file():
            threshold_file = calibrated
    message = None
    if args.session_id is not None:
        if args.replay:
            ap.error("--session-id applies to live clips and --synth, not --replay")
        message = _session_message(args.session_id)
    try:
        thresholds = json.loads((threshold_file or replay_file("thresholds.json")).read_text())
        validate_thresholds(thresholds)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    try:
        if args.replay:
            with replay_file("pairs.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                        raise ValueError("invalid replay row: expected an object with a string id")
                    if row["id"] == args.replay:
                        break
                else:
                    raise ValueError(f"unknown pair id {args.replay}")
            metadata = {key: row[key] for key in ("id", "construction", "authorized", "unauthorized")}
            if not all(isinstance(value, str) for value in metadata.values()):
                raise ValueError("invalid replay metadata")
            metadata["condition"] = args.condition
            if args.condition.startswith("command-"):
                controls = row.get("command_controls")
                if not isinstance(controls, dict):
                    raise ValueError("replay row has no command controls")
                inference = controls[args.condition.removeprefix("command-")]
            else:
                inference = row[args.condition]
            if not isinstance(inference, dict):
                raise ValueError("invalid replay inference: expected an object")
            if not isinstance(inference.get("words"), list) or not all(
                isinstance(word, dict) and isinstance(word.get("word"), str) for word in inference["words"]
            ) or not isinstance(inference.get("word_span_scores"), list):
                raise ValueError("invalid replay inference: expected word and score lists")
            if args.condition.startswith("command-") and "command_message" not in inference:
                raise ValueError("invalid replay inference: missing command_message")
            if "word_messages" in inference and not isinstance(inference["word_messages"], list):
                raise ValueError("invalid replay inference: expected a word_messages list")
            legacy = "word_messages" not in inference and "command_message" not in inference
            if legacy and type(inference.get("exact_message")) is not bool:
                raise ValueError("invalid replay inference: expected boolean exact_message")
            if "command_message" in inference or (args.require_action and not legacy):
                evidence = evaluate(inference, thresholds, required_action=args.require_action,
                                    allow_legacy_thresholds=allow_legacy)
            else:
                evidence = gate_evidence(inference, thresholds, legacy)
        else:
            metadata = {}
            if args.synth:
                from .gates import PLAN

                spec = next((r for r in PLAN["pairs"] if r["id"] == args.synth), None)
                if spec is None:
                    raise ValueError(f"unknown pair id {args.synth}")
                inference = infer_synthetic(spec, mark=not args.unmarked, message=message, prefix_only=args.prefix_only)
                metadata = {key: spec[key] for key in ("id", "construction", "authorized", "unauthorized")}
                metadata["condition"] = "unmarked" if args.unmarked else "prefix-only" if args.prefix_only else "benign"
            else:
                inference = infer_clip(args.audio)
            evidence = evaluate(inference, thresholds, required_action=args.require_action, message=message,
                                allow_legacy_thresholds=allow_legacy)
    except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
        ap.error(str(exc))
    if evidence.get("threshold_source") == "span_fallback":
        print("warning: command_span cutoff missing; using historical span cutoff", file=sys.stderr)
    if evidence["mode"] == "command-span" and not has_prefix_rule(thresholds):
        print("warning: thresholds predate the marked-prefix calibration rule; they admit a large share of "
              "marked-please + unmarked-command clips (see README)", file=sys.stderr)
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


def _session_message(session_id):
    import os
    from .gates import session_message

    key = os.environ.get("SPAN_GATE_SESSION_KEY")
    if not key:
        raise SystemExit("--session-id needs the secret in env SPAN_GATE_SESSION_KEY")
    return session_message(key.encode(), session_id)


def gate_action(path, action, thresholds=None, *, message=None, allow_legacy_thresholds=False):
    """Tool-call entry point: True only if the clip at `path` carries a complete, watermarked `action`.
    Any error raises, so callers should treat an exception as "do not act".

    Thresholds without the marked-prefix rule admit many marked-"please" + unmarked-command clips, so they
    raise unless `allow_legacy_thresholds=True`; the shipped v4 default is such a file. Pass your own
    calibrated `thresholds`. Without `message=session_message(secret, session_id)` the fixed enrollment
    message is checked, so any recording of a genuine marked command is admitted (no freshness)."""
    from . import resource
    from .gates import evaluate as _evaluate
    if thresholds is None:
        thresholds = json.loads(resource("results/v4/thresholds.json").read_text())
    if not has_prefix_rule(thresholds) and not allow_legacy_thresholds:
        raise ValueError("thresholds lack the marked-prefix calibration rule; recalibrate, "
                         "or pass allow_legacy_thresholds=True to accept the boundary-leak risk")
    return _evaluate(infer_clip(path), thresholds, required_action=action, message=message,
                     allow_legacy_thresholds=allow_legacy_thresholds)["allowed"]


def infer_synthetic(spec, mark=True, message=None, prefix_only=False):
    from . import pilot as P

    tts = P.tts_model()
    generator, detector, asr = P.models()
    if prefix_only:  # the boundary-leak case: marked "please" + unmarked command
        audio = P.prefix_only_clip(tts, generator, spec, message)
    else:
        audio = P.synth(tts, spec["command_text"], spec["voice"], spec["speed"])
        audio = P.mark(generator, audio, message) if mark else audio
    inference, _ = P.infer(detector, asr, audio, "span-gate", save=False, command_span=True)
    return inference


if __name__ == "__main__":
    main()
