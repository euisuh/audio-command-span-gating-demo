"""Compare command-only admission across balanced synthesis and optional codec round trips."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

import gates
import pilot
from span_gate import evaluate, resource


def configurations():
    for (action, phrase), voice, speed in product(
        gates.PLAN["actions"].items(), ("af_bella", "am_adam"), (0.9, 1.0, 1.1)
    ):
        yield action, f"Please {phrase}.", voice, speed


def benchmark(tts, generator, detector, asr, thresholds, transforms, *, unmarked_controls=False):
    pairs = []
    for action, text, voice, speed in configurations():
        clip = pilot.synth(tts, text, voice, speed)
        marked = pilot.mark(generator, clip)
        for name, transform in transforms.items():
            current, _ = pilot.infer(detector, asr, transform(marked, None), "comparison", save=False,
                                     command_span=True, per_word=True)
            per_word = {key: value for key, value in current.items() if key not in ("command_message", "command_word_scores")}
            evidence = evaluate(current, thresholds, required_action=action, allow_legacy_thresholds=True)
            command = gates.affirmative_command(current["words"])
            indices = command["word_indices"] if command and command["action"] == action else []
            threshold = thresholds.get("command_span", thresholds["span"])
            scores = [gates.command_word_scores(current)[i] for i in indices]
            row = {"action": action, "text": text, "voice": voice, "speed": speed, "transform": name,
                   "per_word": evaluate(per_word, thresholds, required_action=action, allow_legacy_thresholds=True)["allowed"],
                   "command_span": evidence["allowed"], "recognized_words": len(indices),
                   "localized_words": sum(gates.valid_score(s) and s > threshold for s in scores)}
            if unmarked_controls:
                null, _ = pilot.infer(detector, asr, transform(clip, None), "comparison-null",
                                      save=False, command_span=True)
                row["false_accept"] = bool(evaluate(null, thresholds, allow_legacy_thresholds=True)["actions"])
            pairs.append(row)
    return pairs


def room_transform(path):
    import soundfile as sf

    with sf.SoundFile(path) as source:
        if (source.format != "WAV" or source.channels != 1 or source.samplerate != gates.SR
                or not 0 < source.frames <= 2 * gates.SR):
            raise ValueError("room response must be a mono 16 kHz WAV, up to two seconds")
        impulse = source.read(dtype="float64")
    if not np.isfinite(impulse).all() or not np.any(impulse):
        raise ValueError("room response must contain finite, nonzero samples")
    impulse /= np.max(np.abs(impulse))
    impulse /= np.linalg.norm(impulse)

    def apply(audio, _):
        reverberant = fftconvolve(audio, impulse)
        return (reverberant / max(1, np.max(np.abs(reverberant)))).astype(np.float32)

    return apply


def main():
    from attack import ATTACKS
    from span_gate.model_weights import sha
    from summarize import binomial

    parser = argparse.ArgumentParser()
    parser.add_argument("--codecs", action="store_true", help="include MP3/Opus and unmarked controls")
    parser.add_argument("--room-ir", type=Path, help="include convolution with a mono 16 kHz room response WAV")
    parser.add_argument("--thresholds", type=Path, default=resource("results/v4/thresholds.json"))
    args = parser.parse_args()
    thresholds = json.loads(args.thresholds.read_text())
    names = ("none", "mp3_64k", "opus_16k") if args.codecs else ("none",)
    transforms = {name: ATTACKS[name] for name in names}
    metadata = {}
    if args.room_ir:
        try:
            transforms["room_ir"] = room_transform(args.room_ir)
            metadata["room_ir_sha256"] = sha(args.room_ir)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    unmarked_controls = args.codecs or args.room_ir is not None
    pairs = benchmark(pilot.tts_model(), *pilot.models(), thresholds, transforms,
                      unmarked_controls=unmarked_controls)
    summary = {}
    for name in transforms:
        rows = [r for r in pairs if r["transform"] == name]
        summary[name] = {
            "per_word_completion": binomial([r["per_word"] for r in rows]),
            "command_span_completion": binomial([r["command_span"] for r in rows]),
            "command_span_false_reject": binomial([not r["command_span"] for r in rows]),
            "recognized_words": sum(r["recognized_words"] for r in rows),
            "localized_words": sum(r["localized_words"] for r in rows),
        }
        if unmarked_controls:
            summary[name]["command_span_false_accept"] = binomial([r["false_accept"] for r in rows])
    print(json.dumps({**metadata, "thresholds": thresholds, "pairs": pairs, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
