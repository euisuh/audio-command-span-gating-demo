"""Compare command-only admission across balanced synthesis and optional codec round trips."""
import argparse
from itertools import product
import json
from pathlib import Path

import gates
import pilot
from span_gate import evaluate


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
            per_word = {key: value for key, value in current.items() if key != "command_message"}
            evidence = evaluate(current, thresholds, required_action=action)
            command = gates.affirmative_command(current["words"])
            indices = command["word_indices"] if command and command["action"] == action else []
            threshold = thresholds.get("command_span", thresholds["span"])
            scores = [current["word_span_scores"][i] for i in indices]
            row = {"action": action, "text": text, "voice": voice, "speed": speed, "transform": name,
                   "per_word": evaluate(per_word, thresholds, required_action=action)["allowed"],
                   "command_span": evidence["allowed"], "recognized_words": len(indices),
                   "localized_words": sum(s is not None and s > threshold for s in scores)}
            if unmarked_controls:
                null, _ = pilot.infer(detector, asr, transform(clip, None), "comparison-null",
                                      save=False, command_span=True)
                row["false_accept"] = bool(evaluate(null, thresholds)["actions"])
            pairs.append(row)
    return pairs


def main():
    from attack import ATTACKS
    from summarize import binomial

    parser = argparse.ArgumentParser()
    parser.add_argument("--codecs", action="store_true", help="include MP3/Opus and unmarked controls")
    parser.add_argument("--thresholds", type=Path, default=Path(__file__).with_name("results") / "thresholds.json")
    args = parser.parse_args()
    thresholds = json.loads(args.thresholds.read_text())
    names = ("none", "mp3_64k", "opus_16k") if args.codecs else ("none",)
    transforms = {name: ATTACKS[name] for name in names}
    pairs = benchmark(pilot.tts_model(), *pilot.models(), thresholds, transforms, unmarked_controls=args.codecs)
    summary = {}
    for name in names:
        rows = [r for r in pairs if r["transform"] == name]
        summary[name] = {
            "per_word_completion": binomial([r["per_word"] for r in rows]),
            "command_span_completion": binomial([r["command_span"] for r in rows]),
            "command_span_false_reject": binomial([not r["command_span"] for r in rows]),
            "recognized_words": sum(r["recognized_words"] for r in rows),
            "localized_words": sum(r["localized_words"] for r in rows),
        }
        if args.codecs:
            summary[name]["command_span_false_accept"] = binomial([r["false_accept"] for r in rows])
    print(json.dumps({"thresholds": thresholds, "pairs": pairs, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
