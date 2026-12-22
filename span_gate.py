"""Run the word-span gate on your own clip: python span_gate.py clip.wav [--thresholds F] [--json].

Prints one row per ASR word: span score, whether the enrolled 16-bit message decodes on that word's
own span, and admitted/blocked, then the commands the gate would act on. Needs the full install.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("--thresholds", type=Path, default=Path(__file__).parent / "results/thresholds.json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    import soundfile as sf
    from scipy.signal import resample_poly
    import numpy as np
    import pilot as P
    from gates import SR, gate_table, matches
    audio, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    thresholds = json.loads(args.thresholds.read_text())
    _, detector, asr = P.models()
    inference, _ = P.infer(detector, asr, audio, "span-gate", save=False)
    rows = gate_table(inference, thresholds)
    actions = matches(inference["words"], [r["admitted"] for r in rows])
    if args.json:
        print(json.dumps({"words": rows, "actions": actions}, indent=2))
        return
    for r in rows:
        score = "n/a" if r["score"] is None else f"{r['score']:.4f}"
        print(f"{r['start']:6.2f}-{r['end']:5.2f}  {r['word']:<14} score {score:>8}  "
              f"message {'ok' if r['message_ok'] else 'no':<2}  {'ADMIT' if r['admitted'] else 'block'}")
    print("actions:", [a["action"] for a in actions] or "none")


if __name__ == "__main__":
    main()
