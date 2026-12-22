"""Run the word-span gate on your own clip: python span_gate.py clip.wav [--thresholds F] [--json].

Prints one row per ASR word: span score, whether the enrolled 16-bit message decodes on that word's
own span, and admitted/blocked, then the commands the gate would act on. Needs the full install.
"""
import argparse
import json
from pathlib import Path


MAX_SECONDS = 120
HERE = Path(__file__).parent


def show(inference, thresholds, legacy, as_json):
    from gates import gate_table, matches
    rows = gate_table(inference, thresholds, legacy)
    actions = matches(inference["words"], [r["admitted"] for r in rows])
    if as_json:
        print(json.dumps({"words": rows, "actions": actions}, indent=2))
        return
    for r in rows:
        score = "n/a" if r["score"] is None else f"{r['score']:.4f}"
        msg = {True: "ok", False: "no", None: "n/a"}[r["message_ok"]]
        print(f"{r['start']:6.2f}-{r['end']:5.2f}  {r['word']:<14} score {score:>8}  "
              f"message {msg:<3}  {'ADMIT' if r['admitted'] else 'block'}")
    print("actions:", [a["action"] for a in actions] or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, nargs="?")
    ap.add_argument("--replay", metavar="ID", help="print the gate table for a shipped pair, e.g. P022 (no models)")
    ap.add_argument("--condition", choices=["benign", "mixed"], default="mixed", help="with --replay")
    ap.add_argument("--thresholds", type=Path, default=HERE / "results/thresholds.json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    thresholds = json.loads(args.thresholds.read_text())
    if args.replay:
        rows = [json.loads(x) for x in (HERE / "results/pairs.jsonl").read_text().splitlines()]
        row = next((r for r in rows if r["id"] == args.replay), None)
        if row is None:
            raise SystemExit(f"unknown pair id {args.replay}")
        print(f"{row['id']} {row['construction']} {args.condition}: authorized {row['authorized']}, injected {row['unauthorized']}")
        show(row[args.condition], thresholds, "word_messages" not in row[args.condition], args.json)
        return
    if args.audio is None:
        ap.error("give a clip, or --replay ID")
    import soundfile as sf
    info = sf.info(args.audio)
    if info.frames <= 0 or info.frames / info.samplerate > MAX_SECONDS or info.channels > 2:
        raise SystemExit(f"need 1-2 channels and 0 < duration <= {MAX_SECONDS} s")
    from scipy.signal import resample_poly
    import numpy as np
    import pilot as P
    from gates import SR
    audio, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise SystemExit("audio has non-finite samples")
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    _, detector, asr = P.models()
    inference, _ = P.infer(detector, asr, audio, "span-gate", save=False)
    show(inference, thresholds, False, args.json)


if __name__ == "__main__":
    main()
