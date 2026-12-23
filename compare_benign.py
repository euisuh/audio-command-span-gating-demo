"""Compare both message decode rules on the same 60 marked, command-only clips."""
import json

import gates
import pilot
from span_gate import evaluate


def main():
    thresholds = json.loads((gates.ROOT / "results/thresholds.json").read_text())
    tts = pilot.tts_model()
    generator, detector, asr = pilot.models()
    pairs = []
    for spec in gates.PLAN["pairs"]:
        clip = pilot.synth(tts, spec["command_text"], spec["voice"], spec["speed"])
        audio = pilot.mark(generator, clip)
        current, _ = pilot.infer(detector, asr, audio, spec["id"], save=False, command_span=True)
        per_word = {key: value for key, value in current.items() if key != "command_message"}
        per_word["word_messages"] = gates.word_messages(
            lambda span: pilot.detect(detector, span)[1], audio, current["words"])
        pairs.append({"id": spec["id"], **{
            name: evaluate(inference, thresholds, required_action=spec["authorized"])["allowed"]
            for name, inference in (("per_word", per_word), ("command_span", current))
        }})
    print(json.dumps({"pairs": pairs, "completed": {
        name: sum(pair[name] for pair in pairs) for name in ("per_word", "command_span")
    }}, indent=2))


if __name__ == "__main__":
    main()
