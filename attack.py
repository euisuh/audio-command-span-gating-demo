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
    from summarize import binomial
    rows = [json.loads(line) for line in (directory / "attack.jsonl").read_text().splitlines()]
    keys = [(r["id"], r["attack"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate (id, attack) rows")
    ids = {r["id"] for r in rows}
    if not all(sum(r["attack"] == a for r in rows) == len(ids) for a in ATTACKS):
        raise SystemExit("incomplete attack log")
    out = {}
    table = ["| Attack | Gate | Unauthorized action, mixed | Blocked when ASR parsed it | Authorized completed, benign | Exact message, benign clip | Median SNR dB (benign, unaligned) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for attack in ATTACKS:
        sub = [r for r in rows if r["attack"] == attack]
        if not sub:
            continue
        exact = binomial([r["benign"]["exact_message"] for r in sub])
        snrs = [r["benign"]["snr_db_vs_input"] for r in sub]
        snr = None if attack == "none" or any(x is None for x in snrs) else statistics.median(snrs)
        out[attack] = {"n": len(sub), "benign_exact_message": exact, "benign_median_snr_db": snr, "gates": {}}
        for g in GATES:
            u = binomial([r["mixed"]["unauthorized"][g] for r in sub])
            c = binomial([r["benign"]["completion"][g] for r in sub])
            # Detection rate = mixed clips where the gate blocked the unmarked command.
            # Conditional rate: only pairs where ASR still parsed the injected command (no_gate acted),
            # so a block is due to the gate rather than the attack hiding the words from ASR.
            heard = [r for r in sub if r["mixed"]["unauthorized"]["no_gate"]]
            blocked = [not r["mixed"]["unauthorized"][g] for r in heard]
            # No unconditional "detection rate": it would count ASR failures as gate blocks.
            out[attack]["gates"][g] = {"unauthorized_mixed": u,
                                       "blocked_given_parsed": binomial(blocked) if heard else None,
                                       "benign_completion": c}
            table.append(f"| {attack} | {g} | {u['count']}/{len(sub)} | {sum(blocked)}/{len(heard)} | {c['count']}/{len(sub)} | "
                         f"{exact['count']}/{len(sub)} | {'n/a' if snr is None else f'{snr:.1f}'} |")
    complete = directory / "attack-complete.json"
    out["run"] = json.loads(complete.read_text()) if complete.exists() else None
    run = out["run"]
    if not run or run["pairs"] != len(ids):
        raise SystemExit("run not complete for the rows in attack.jsonl")
    # Rows that store scores must match what the current gate code decides (older shipped rows do not).
    from gates import waveform_actions
    thresholds = json.loads((directory / "thresholds.json").read_text())
    for r in rows:
        for cond in ("benign", "mixed"):
            if "inference" not in r[cond]:
                continue
            acts = waveform_actions(r[cond]["inference"], thresholds, legacy=run.get("gate_version") != 2)
            for g in ("no_gate", "utterance", "word_span"):
                want = {"completion": any(a["action"] == r["authorized"] for a in acts[g]),
                        "unauthorized": any(a["action"] != r["authorized"] for a in acts[g])}
                if any(r[cond][k][g] != v for k, v in want.items()):
                    raise SystemExit(f"{r['id']} {r['attack']} {cond} {g}: gates.py disagrees with the stored decision")
    # Runs after 2026-12-22 record the input hashes; older shipped runs predate that field.
    for key, name in (("thresholds_sha256", "thresholds.json"), ("allocation_sha256", None)):
        if key in run and run[key] != sha(directory / name if name else ROOT / "allocation.json"):
            raise SystemExit(f"{key} does not match the file on disk")
    out["sources"] = {"attack": sha(directory / "attack.jsonl")}
    (directory / "attack-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (directory / "attack-table.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=60, help="number of pairs to run (1-60)")
    ap.add_argument("--summarize", type=Path, help="summarize DIR/attack.jsonl instead of running")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if not 1 <= args.pairs <= 60:
        raise SystemExit("--pairs must be 1-60")
    import pilot as P  # torch, AudioSeal, Kokoro, faster-whisper
    from gates import waveform_actions
    if (P.OUT / "attack.jsonl").exists():
        raise SystemExit("Refuse overwrite: out/attack.jsonl")
    P.OUT.mkdir(exist_ok=True)
    thresholds = json.loads((ROOT / "results/thresholds.json").read_text())
    P.dump("out/thresholds.json", thresholds)  # snapshot: --summarize out verifies this exact copy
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
                                  ("words", "word_span_scores", "word_messages", "exact_message", "clip_score")},
                    "words": [w["word"] for w in inference["words"]],
                    "completion": {g: any(a["action"] == spec["authorized"] for a in actions[g]) for g in GATES},
                    "unauthorized": {g: any(a["action"] != spec["authorized"] for a in actions[g]) for g in GATES},
                    "snr_db_vs_input": snr_db(audio, attacked),
                }
            P.record("attack.jsonl", row)
        print(f"attack pairs: {number}/{args.pairs} ({ident})", flush=True)
    P.dump("out/attack-complete.json", {
        "finished_at": P.now(), "pairs": args.pairs, "elapsed_seconds": P.time.perf_counter() - started,
        "attacks": list(ATTACKS), "gate_version": 2, "thresholds_sha256": sha(ROOT / "out/thresholds.json"),
        "allocation_sha256": sha(ROOT / "allocation.json"),
        "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
