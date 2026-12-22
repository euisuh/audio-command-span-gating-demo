"""Run the word-span gate on your own clip: python span_gate.py clip.wav [--thresholds F] [--json].

Prints one row per ASR word: span score, whether the enrolled 16-bit message decodes on that word's
own span, and admitted/blocked, then the commands the gate would act on. Needs the full install.
"""
import argparse
import json
from pathlib import Path


MAX_SECONDS = 120
MAX_SAMPLE_RATE = 48000
MAX_FRAMES = MAX_SECONDS * MAX_SAMPLE_RATE
HERE = Path(__file__).parent


def evaluate(inference, thresholds, *, required_action=None):
    """Evaluate trusted per-word inference for a voice-agent integration."""
    from gates import PATTERNS, matches

    if required_action is not None and required_action not in PATTERNS:
        raise ValueError(f"unknown action {required_action!r}")
    evidence = gate_evidence(inference, thresholds, legacy=False)
    evidence["required_action"] = required_action
    if required_action is not None:
        evidence["allowed"] = any(a["action"] == required_action for a in evidence["actions"])
        evidence["reason"] = None
        if not evidence["allowed"]:
            words = inference["words"]
            recognized = matches(words, [True] * len(words))
            evidence["reason"] = ("word_evidence_rejected" if any(a["action"] == required_action for a in recognized)
                                  else "action_not_recognized")
    return evidence


def gate_evidence(inference, thresholds, legacy):
    from gates import gate_table, matches

    rows = gate_table(inference, thresholds, legacy)
    actions = matches(inference["words"], [r["admitted"] for r in rows])
    return {"mode": "legacy" if legacy else "per-word", "words": rows, "actions": actions}


def show(inference, thresholds, legacy, as_json, metadata):
    evidence = gate_evidence(inference, thresholds, legacy)
    rows, actions = evidence["words"], evidence["actions"]
    if as_json:
        print(json.dumps({**metadata, **evidence}, indent=2))
        return actions
    if metadata:
        print(f"{metadata['id']} {metadata['construction']} {metadata['condition']}: "
              f"authorized {metadata['authorized']}, injected {metadata['unauthorized']}")
    if legacy:
        print("legacy run: clip-level message")
    for r in rows:
        score = "n/a" if r["score"] is None else f"{r['score']:.4f}"
        msg = {True: "ok", False: "no", None: "n/a"}[r["message_ok"]]
        timing = "-".join(f"{t:.2f}" if type(t) in (float, int) else "n/a"
                          for t in (r["start"], r["end"]))
        print(f"{timing:>12}  {r['word']:<14} score {score:>8}  "
              f"message {msg:<3}  {'ADMIT' if r['admitted'] else 'block'}")
    print("actions:", [a["action"] for a in actions] or "none")
    return actions


def read_audio(path):
    import soundfile as sf

    with sf.SoundFile(path) as source:
        rate, frames = source.samplerate, source.frames
        if not (1 <= source.channels <= 2 and 8000 <= rate <= MAX_SAMPLE_RATE
                and 0 < frames <= min(MAX_FRAMES, MAX_SECONDS * rate)):
            raise SystemExit(f"need 1-2 channels, 8-{MAX_SAMPLE_RATE // 1000} kHz, and 0 < duration <= {MAX_SECONDS} s")
        return source.read(frames=frames, dtype="float32", always_2d=True), rate


def main():
    from gates import PATTERNS

    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, nargs="?")
    ap.add_argument("--replay", metavar="ID", help="print the gate table for a shipped pair, e.g. P022 (no models)")
    ap.add_argument("--condition", choices=["benign", "mixed"], default="mixed", help="with --replay")
    ap.add_argument("--replay-dir", type=Path, default=HERE / "results",
                    help="directory containing pairs.jsonl and thresholds.json")
    ap.add_argument("--synth", metavar="ID", help="synthesize and gate the benign clip for an allocation ID")
    ap.add_argument("--thresholds", type=Path, help="override the replay directory threshold file")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-action", metavar="ACTION", choices=sorted(PATTERNS),
                    help="exit 3 if the action lacks admitted word indices (per-word runs only)")
    args = ap.parse_args()
    if sum(value is not None for value in (args.replay, args.synth, args.audio)) != 1:
        ap.error("give exactly one of a clip, --replay ID, or --synth ID")
    thresholds = json.loads((args.thresholds or args.replay_dir / "thresholds.json").read_text())
    if args.replay:
        rows = [json.loads(x) for x in (args.replay_dir / "pairs.jsonl").read_text().splitlines()]
        row = next((r for r in rows if r["id"] == args.replay), None)
        if row is None:
            raise SystemExit(f"unknown pair id {args.replay}")
        metadata = {key: row[key] for key in ("id", "construction", "authorized", "unauthorized")}
        metadata["condition"] = args.condition
        inference = row[args.condition]
        legacy = "word_messages" not in inference
    elif args.synth:
        from gates import PLAN

        spec = next((r for r in PLAN["pairs"] if r["id"] == args.synth), None)
        if spec is None:
            raise SystemExit(f"unknown pair id {args.synth}")
        inference = infer_synthetic(spec)
        metadata = {key: spec[key] for key in ("id", "construction", "authorized", "unauthorized")}
        metadata["condition"] = "benign"
        legacy = False
    else:
        inference = infer_clip(args.audio)
        metadata, legacy = {}, False
    actions = show(inference, thresholds, legacy, args.json, metadata)
    if args.require_action is not None and (legacy or not any(a["action"] == args.require_action for a in actions)):
        raise SystemExit(3)


def infer_clip(path):
    from scipy.signal import resample_poly
    import numpy as np
    from gates import SR
    audio, sr = read_audio(path)
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise SystemExit("audio has non-finite samples")
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    import pilot as P
    _, detector, asr = P.models()
    inference, _ = P.infer(detector, asr, audio, "span-gate", save=False)
    return inference


def infer_synthetic(spec):
    import numpy as np
    import pilot as P

    tts = P.tts_model()
    generator, detector, asr = P.models()
    audio = np.concatenate([P.synth(tts, spec[field], spec["voice"], spec["speed"])
                            for field in ("command_text", "filler_text")])
    inference, _ = P.infer(detector, asr, P.mark(generator, audio), "span-gate", save=False)
    return inference


if __name__ == "__main__":
    main()
