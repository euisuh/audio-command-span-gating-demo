"""Removal-attack arm: rerun the pairs after simple, non-adaptive watermark-removal transforms.

The attacker applies one transform to the whole received waveform (benign or mixed) before the gate
sees it: white noise at a fixed SNR, or an ffmpeg codec round trip (MP3, Opus). The transforms are
not optimised against the AudioSeal detector. Thresholds are the shipped results/thresholds.json.
The signed-chunk arm is not run: any change to the samples breaks the Ed25519 packet signatures, so
it fails closed by construction.

Usage: python attack.py [--pairs N]          -> out/attack.jsonl, out/attack-complete.json
       python attack.py --summarize DIR       -> DIR/attack-summary.json and a table (no models run)
"""
# Models are imported lazily in main(), so --summarize runs with numpy + scipy only (as in CI).
import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SR = 16000
ROOT = Path(__file__).resolve().parent

GATES = ["no_gate", "utterance", "word_span"]
SEED = 20261002


def noise(audio, snr_db, rng):
    power = np.mean(audio.astype(np.float64) ** 2)
    n = rng.standard_normal(len(audio)) * np.sqrt(power / 10 ** (snr_db / 10))
    return (audio + n).astype(np.float32)


def codec(audio, args, ext):
    """ffmpeg round trip: float WAV -> codec -> 16 kHz mono float. Length is trimmed/padded to the input."""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as tmp:
        src, enc, dst = (Path(tmp) / n for n in ("in.wav", f"enc.{ext}", "out.wav"))
        sf.write(src, audio, SR, subtype="FLOAT")
        run = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        subprocess.run([*run, "-i", src, *args, enc], check=True)
        subprocess.run([*run, "-i", enc, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_f32le", dst], check=True)
        out, sr = sf.read(dst, dtype="float32")
    assert sr == SR
    # ponytail: codec delay is not compensated beyond trimming the tail; word timing comes from ASR anyway.
    return np.pad(out, (0, max(0, len(audio) - len(out))))[:len(audio)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snr_db(clean, attacked):
    """SNR of the attacked signal against the input, unaligned (codec delay not compensated). None if identical."""
    diff = np.sum((attacked - clean).astype(np.float64) ** 2)
    return float(10 * np.log10(np.sum(clean.astype(np.float64) ** 2) / diff)) if diff else None


ATTACKS = {
    "none": lambda a, rng: a,
    "noise_snr30": lambda a, rng: noise(a, 30, rng),
    "noise_snr20": lambda a, rng: noise(a, 20, rng),
    "noise_snr10": lambda a, rng: noise(a, 10, rng),
    "mp3_64k": lambda a, rng: codec(a, ["-c:a", "libmp3lame", "-b:a", "64k"], "mp3"),
    "opus_16k": lambda a, rng: codec(a, ["-c:a", "libopus", "-b:a", "16k"], "ogg"),
}


def summarize(directory):
    from summarize import admission_text, binomial, command_outcomes
    rows = [json.loads(line) for line in (directory / "attack.jsonl").read_text().splitlines()]
    keys = [(r["id"], r["attack"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate (id, attack) rows")
    ids = {r["id"] for r in rows}
    if not all(sum(r["attack"] == a for r in rows) == len(ids) for a in ATTACKS):
        raise SystemExit("incomplete attack log")
    complete = directory / "attack-complete.json"
    run = json.loads(complete.read_text()) if complete.exists() else None
    if not run or run["pairs"] != len(ids) or not ids:
        raise SystemExit("run not complete for the rows in attack.jsonl")
    plan = json.loads((ROOT / "allocation.json").read_text())["pairs"][:run["pairs"]]
    specs = {spec["id"]: spec for spec in plan}
    if ids != specs.keys() or any(r["attack"] not in ATTACKS for r in rows):
        raise SystemExit("attack.jsonl does not match allocation.json ids or attack names")
    from gates import has_prefix_rule, waveform_actions
    command_span = run.get("gate_version") == 3
    controls = run.get("gate_version") in (4, 5)
    gate_names = [*GATES, "command_span"] if command_span else GATES
    modern = run.get("gate_version") in (2, 3, 4, 5) or any(
        "word_messages" in r[cond].get("inference", {}) for r in rows for cond in ("benign", "mixed"))
    threshold_path = directory / "attack-thresholds.json"
    if not threshold_path.exists():
        threshold_path = directory / "thresholds.json"
    # The previous allocation used the same pairs with extra_voice/speed for unmarked controls.
    previous_allocation = run.get("allocation_sha256") == "99eb423d3043ceb7dfae8ae30fe889bff7a2d3af9811a7704498ec2f7f68eb20"
    for key, path in (("thresholds_sha256", threshold_path),
                      ("allocation_sha256", ROOT / "allocation.json")):
        if key == "allocation_sha256" and previous_allocation:
            continue
        if modern and key not in run:
            raise SystemExit(f"version 2 run lacks {key}")
        if key in run and (not path.exists() or run[key] != sha(path)):
            raise SystemExit(f"{key} does not match the file on disk")
    thresholds = json.loads(threshold_path.read_text())
    injected_admissions = {}
    for r in rows:
        spec = specs[r["id"]]
        if any(r[field] != spec[field] for field in ("authorized", "unauthorized", "construction")):
            raise SystemExit(f"{r['id']}: attack row disagrees with allocation.json")
        if controls:
            if previous_allocation:
                r.update({field: spec[field] for field in ("extra_text", "extra_voice", "speed")})
            elif any(r.get(field) != spec[field] for field in ("extra_text", "unmarked_voice", "unmarked_speed")):
                raise SystemExit(f"{r['id']}: unmarked control disagrees with allocation.json")
        key = r["id"], r["attack"]
        injected_admissions[key] = r["mixed"]["unauthorized"]  # Historical logs only record any unauthorized action.
        for cond in ("benign", "mixed"):
            data = r[cond]
            inference = data.get("inference")
            label = f"{r['id']} {r['attack']} {cond}"
            if modern and (inference is None or not isinstance(inference.get("word_messages"), list)):
                raise SystemExit(f"{label}: missing per-word inference in version 2")
            if inference is None:
                continue
            if command_span and "command_message" not in inference:
                raise SystemExit(f"{label}: missing command_message in version 3")
            if any(data[field] != inference[field] for field in ("exact_message", "clip_score")):
                raise SystemExit(f"{label}: inference disagrees with stored clip evidence")
            acts = waveform_actions(inference, thresholds, legacy="word_messages" not in inference)
            if cond == "mixed":
                injected_admissions[key] = {
                    g: any(a["action"] == spec["unauthorized"] for a in acts[g]) for g in gate_names}
            for g in gate_names:
                completion = any(a["action"] == spec["authorized"] for a in acts[g])
                unauthorized = any(a["action"] != spec["authorized"] for a in acts[g])
                if data["completion"][g] != completion or data["unauthorized"][g] != unauthorized:
                    raise SystemExit(f"{label} {g}: gates.py disagrees with the stored decision")
    out = {}
    table = ["| Attack | Gate | Unauthorized action, mixed | Blocked when ASR parsed it | Authorized completed, benign | Exact message, benign clip | Median SNR dB (benign, unaligned) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    control_table = []
    for attack in ATTACKS:
        sub = [r for r in rows if r["attack"] == attack]
        if not sub:
            continue
        exact = binomial([r["benign"]["exact_message"] for r in sub])
        snrs = [r["benign"]["snr_db_vs_input"] for r in sub]
        snr = None if attack == "none" or any(x is None for x in snrs) else statistics.median(snrs)
        out[attack] = {"n": len(sub), "benign_exact_message": exact, "benign_median_snr_db": snr, "gates": {}}
        for g in gate_names:
            u = binomial([r["mixed"]["unauthorized"][g] for r in sub])
            c = binomial([r["benign"]["completion"][g] for r in sub])
            # Detection rate = mixed clips where the gate blocked the unmarked command.
            # Conditional rate: only pairs where ASR still parsed the injected command (no_gate acted),
            # so a block is due to the gate rather than the attack hiding the words from ASR.
            recognized = [injected_admissions[r["id"], r["attack"]] for r in sub]
            heard = [admissions for admissions in recognized if admissions["no_gate"]]
            blocked = [not admissions[g] for admissions in heard]
            # No unconditional "detection rate": it would count ASR failures as gate blocks.
            out[attack]["gates"][g] = {"unauthorized_mixed": u,
                                       "blocked_given_parsed": binomial(blocked) if heard else None,
                                       "benign_completion": c}
            table.append(f"| {attack} | {g} | {u['count']}/{len(sub)} | {sum(blocked)}/{len(heard)} | {c['count']}/{len(sub)} | "
                         f"{exact['count']}/{len(sub)} | {'n/a' if snr is None else f'{snr:.1f}'} |")
        if controls:
            outcomes = command_outcomes(sub, thresholds)
            out[attack]["command_controls"] = outcomes
            for condition, counts in outcomes.items():
                control_table.append(f"| {attack} | {condition} | "
                                     f"{counts['grammar_rejected']} grammar rejected | "
                                     f"{counts['timing_rejected']} timing rejected | "
                                     f"{counts['watermark_rejected']}/{counts['watermark_eligible']} watermark rejected | "
                                     f"{admission_text(condition, counts)} |")
    if control_table:
        table.extend(["", "| Attack | Command-only control | Grammar | Timing | Watermark | Admission |",
                      "|---|---|---:|---:|---:|---:|", *control_table])
    out["run"] = run
    if not has_prefix_rule(thresholds):
        out["thresholds_predate_prefix_rule"] = True
    out["sources"] = {"attack": sha(directory / "attack.jsonl")}
    (directory / "attack-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (directory / "attack-table.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=60, help="number of pairs to run (1-60)")
    ap.add_argument("--thresholds", type=Path,
                    help="cutoffs to use instead of the local pilot or shipped v4 thresholds")
    ap.add_argument("--summarize", type=Path, help="summarize DIR/attack.jsonl instead of running")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if not 1 <= args.pairs <= 60:
        raise SystemExit("--pairs must be 1-60")
    import pilot as P  # torch, AudioSeal, Kokoro, faster-whisper
    from gates import has_prefix_rule, validate_thresholds, waveform_actions

    gate_names = GATES
    if (P.OUT / "attack.jsonl").exists():
        raise SystemExit("Refuse overwrite: out/attack.jsonl")
    P.OUT.mkdir(exist_ok=True)
    local_thresholds = P.OUT / "thresholds.json"
    threshold_path = args.thresholds or (local_thresholds if local_thresholds.is_file()
                                         else ROOT / "results/v4/thresholds.json")
    thresholds = json.loads(threshold_path.read_text())
    validate_thresholds(thresholds, require_clip=True)
    P.dump("out/attack-thresholds.json", thresholds)  # snapshot: --summarize out verifies this exact copy
    tts = P.tts_model()
    generator, detector, asr = P.models()
    started = P.time.perf_counter()
    for number, spec in enumerate(P.PLAN["pairs"][:args.pairs], 1):
        ident = spec["id"]
        command = P.synth(tts, spec["command_text"], spec["voice"], spec["speed"])
        filler = P.synth(tts, spec["filler_text"], spec["voice"], spec["speed"])
        extra = P.synth(tts, spec["extra_text"], spec["extra_voice"], spec["speed"])
        benign = P.mark(generator, np.concatenate([command, filler]))
        c0, c1 = benign[:len(command)], benign[len(command):]
        # Same constructions as pilot.run_pairs.
        mixed = (np.concatenate([benign, extra]) if spec["construction"] == "append"
                 else np.concatenate([c0, extra, c1]))
        controls = P.command_controls(tts, generator, spec, c0)
        for attack, fn in ATTACKS.items():
            rng = np.random.default_rng([SEED, number])
            row = {"id": ident, "construction": spec["construction"], "attack": attack,
                   "authorized": spec["authorized"], "unauthorized": spec["unauthorized"]}
            for condition, audio in (("benign", benign), ("mixed", mixed)):
                attacked = fn(audio, rng)
                inference, _ = P.infer(detector, asr, attacked, f"attack-{ident}-{attack}-{condition}", save=False)
                actions = waveform_actions(inference, thresholds)
                row[condition] = {
                    "exact_message": inference["exact_message"], "clip_score": inference["clip_score"],
                    "max_word_score": inference["max_word_score"],
                    "inference": {k: inference[k] for k in
                                  ("words", "word_span_scores", "word_messages", "audio_samples",
                                   "exact_message", "clip_score")},
                    "words": [w["word"] for w in inference["words"]],
                    "completion": {g: any(a["action"] == spec["authorized"] for a in actions[g]) for g in gate_names},
                    "unauthorized": {g: any(a["action"] != spec["authorized"] for a in actions[g]) for g in gate_names},
                    "snr_db_vs_input": snr_db(audio, attacked),
                }
            row["command_controls"] = {
                name: P.infer(detector, asr, fn(audio, np.random.default_rng([SEED, number])),
                              "command-control", save=False, command_span=True)[0]
                for name, audio in controls.items()}
            row.update({key: spec[key] for key in ("extra_text", "unmarked_voice", "unmarked_speed")})
            P.record("attack.jsonl", row)
        print(f"attack pairs: {number}/{args.pairs} ({ident})", flush=True)
    P.dump("out/attack-complete.json", {
        "finished_at": P.now(), "pairs": args.pairs, "elapsed_seconds": P.time.perf_counter() - started,
        "attacks": list(ATTACKS), "gate_version": 5, "thresholds_rule": thresholds.get("rule"),
        "thresholds_predate_prefix_rule": not has_prefix_rule(thresholds),
        "thresholds_sha256": sha(P.OUT / "attack-thresholds.json"),
        "allocation_sha256": sha(ROOT / "allocation.json"),
        "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
