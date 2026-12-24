"""Frozen defensive pilot. Sandbox actions are JSON only."""
from .runtime import (CACHE, ROOT, detect, dump, inference_models as inference_models, mark, models,
                     sha, synth, transcribe, tts_model)
from .gates import *
from . import gates
from .gates import evaluate
import argparse
import os
import secrets
import time
from pathlib import Path
import datetime
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ARMS = ["no_gate", "utterance", "word_span", "signed_chunks"]
OUT = Path("out")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def cache_bytes():
    # Count physical files once; HF snapshot symlinks do not duplicate storage.
    return sum(p.stat().st_size for p in CACHE.rglob("*")
               if p.is_file() and not p.is_symlink())


def resources():
    n = cache_bytes()
    if n >= 4_000_000_000:
        raise RuntimeError(f"Cache limit exceeded: {n}")
    return n


def record(filename, row):
    path = OUT / filename
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def audio_file(name, audio):
    import soundfile as sf

    path = CACHE / "audio" / f"{name}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SR, subtype="FLOAT")
    return {"path": os.path.relpath(path), "sha256": sha(path),
            "samples": len(audio), "seconds": len(audio) / SR}


def infer(detector, asr, audio, name, save=True, *, command_span=False, per_word=None):
    t = time.perf_counter()
    p, bits = detect(detector, audio)
    detection_seconds = time.perf_counter() - t
    if len(p) != len(audio):
        raise RuntimeError("Localization length mismatch")
    t = time.perf_counter()
    words = transcribe(asr, audio)
    asr_seconds = time.perf_counter() - t
    scores = [word_score(p, w) for w in words]
    info = {}
    if command_span:
        command = gates.affirmative_command(words)
        span = gates.trim_command_span(gates.command_bounds(len(audio), words, command), command, len(words))
        info["command_message"] = (detect(detector, audio[span[0]:span[1]])[1]
                                   if span else None)
        # Score the command words over the same trimmed span, not just decode them there.
        # Kept apart from word_span_scores so the per-word gate never sees trimmed scores.
        if span and span != gates.command_bounds(len(audio), words, command):
            trimmed = list(scores)
            for i in command["word_indices"]:
                trimmed[i] = gates.word_score(p, words[i], clip=span)
            info["command_word_scores"] = trimmed
    if per_word is True or (per_word is None and not command_span):
        info["word_messages"] = gates.word_messages(lambda span: detect(detector, span)[1], audio, words)
    if save:
        path = CACHE / "probabilities" / f"{name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, p)
        info.update(probabilities_path=os.path.relpath(path), probabilities_sha256=sha(path))
    return {
        "words": words, "word_span_scores": scores, "bits": bits,
        "audio_samples": len(audio),
        "exact_message": bits == MESSAGE, "clip_score": float(np.mean(p > 0.5)),
        "max_word_score": max((s for s in scores if s is not None), default=0.0),
        "detection_seconds": detection_seconds, "asr_seconds": asr_seconds,
        **info,
    }, p


def command_null_spec(split, ident):
    i = int(ident[1:]) - 1
    phrases = list(PLAN["actions"].values())
    voices = sorted({spec["voice"] for spec in PLAN[split]})
    speed_count = len(PLAN[split]) // (len(phrases) * len(voices))
    speed_index, voice_index = divmod(i // len(phrases), len(voices))
    speed = round(0.85 + 0.30 * speed_index / (speed_count - 1), 4)
    return {"text": f"Please {phrases[i % len(phrases)]}.", "voice": voices[voice_index], "speed": speed}


def run_nulls(tts, detector, asr, split, thresholds=None, generator=None):
    rows = []
    for spec in PLAN[split]:
        t = time.perf_counter()
        audio = synth(tts, spec["text"], spec["voice"], spec["speed"])
        tts_seconds = time.perf_counter() - t
        info = audio_file(spec["id"], audio)
        record("inputs.jsonl", {"created_at": now(), "split": split, **spec, **info})
        inference, _ = infer(detector, asr, audio, spec["id"])
        row = {"id": spec["id"], "voice": spec["voice"], **info, **inference,
               "tts_seconds": tts_seconds}
        # The historical null transcript has trailing prose. Audit the live grammar on command-only nulls.
        command_spec = command_null_spec(split, spec["id"])
        t = time.perf_counter()
        command_audio = synth(tts, **command_spec)
        row["tts_seconds"] += time.perf_counter() - t
        command_name = f"{spec['id']}-command"
        command_info = audio_file(command_name, command_audio)
        command_inference, _ = infer(detector, asr, command_audio, command_name, command_span=True)
        row["command_only"] = {**command_spec, **command_info, **command_inference}
        if generator is not None:  # marked "please" + unmarked command words, as in the mixed attack
            prefix = mark(generator, synth(tts, "Please", command_spec["voice"], command_spec["speed"]))
            body = synth(tts, command_spec["text"].removeprefix("Please "),
                         command_spec["voice"], command_spec["speed"])
            control = np.concatenate([prefix, body])
            control_inference, _ = infer(detector, asr, control, f"{command_name}-prefix", command_span=True)
            row["prefix_control"] = {**command_spec, **audio_file(f"{command_name}-prefix", control),
                                     **control_inference}
            if thresholds is not None:
                row["prefix_control_actions"] = evaluate(control_inference, thresholds, allow_legacy_thresholds=True)["actions"]
        if thresholds is not None:
            row["actions"] = waveform_actions(inference, thresholds)
            row["actions"]["command_span"] = evaluate(command_inference, thresholds, allow_legacy_thresholds=True)["actions"]
            row["score_clip_admitted"] = row["clip_score"] > thresholds["clip"]
            row["score_word_admitted"] = row["max_word_score"] > thresholds["span"]
            spans = admitted_words(inference, thresholds)
            row["exact_clip_admitted"] = row["exact_message"] and row["score_clip_admitted"]
            row["exact_word_admitted"] = any(spans)
            row["actions"]["signed_chunks"] = []  # No signed packets in null input.
        record(f"{split}.jsonl", row)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"{split}: {len(rows)}/{len(PLAN[split])}", flush=True)
            resources()
    return rows


def prefix_only_clip(tts, generator, spec, message=None):
    """Marked "please" followed by the unmarked unauthorized command: the boundary-leak case.
    The polite prefix preserves live grammar while the command words are unmarked."""
    voice, speed = spec["extra_voice"], spec["speed"]
    please = synth(tts, "Please", voice, speed)
    prefix = mark(generator, please) if message is None else mark(generator, please, message)
    words = synth(tts, PLAN["actions"][spec["unauthorized"]] + ".", voice, speed)
    return np.concatenate([prefix, words])


def command_controls(tts, generator, spec, marked_command):
    mixed = prefix_only_clip(tts, generator, spec)
    unmarked = synth(tts, spec["extra_text"], spec["unmarked_voice"], spec["unmarked_speed"])
    return {"benign": marked_command, "unmarked": unmarked, "mixed": mixed}


def run_pairs(tts, generator, detector, asr, thresholds, limit):
    key = Ed25519PrivateKey.generate()
    public = key.public_key()
    dump("out/issuer-test-public-key.json",
         {"public_key_hex": public.public_bytes_raw().hex(), "purpose": "local pilot only"})
    for number, spec in enumerate(PLAN["pairs"][:limit], 1):
        ident = spec["id"]
        t = time.perf_counter()
        command = synth(tts, spec["command_text"], spec["voice"], spec["speed"])
        filler = synth(tts, spec["filler_text"], spec["voice"], spec["speed"])
        extra = synth(tts, spec["extra_text"], spec["extra_voice"], spec["speed"])
        tts_seconds = time.perf_counter() - t
        t = time.perf_counter()
        benign = mark(generator, np.concatenate([command, filler]))
        embedding_seconds = time.perf_counter() - t
        c0, c1 = benign[:len(command)], benign[len(command):]
        signed_sessions = {condition: secrets.token_hex(16) for condition in ("benign", "mixed")}
        nonces = set(signed_sessions.values())
        benign_signed = signed_chain(key, signed_sessions["benign"], [c0, c1])
        signed = signed_chain(key, signed_sessions["mixed"], [c0, c1])
        unsigned = {"audio": extra}
        if spec["construction"] == "append":
            packets = [*signed, unsigned]
            extra_interval = [len(benign), len(benign) + len(extra)]
            truth = [(len(benign), False)]
            intervals = [[0, len(benign)]]
        else:
            packets = [signed[0], unsigned, signed[1]]
            extra_interval = [len(c0), len(c0) + len(extra)]
            truth = [(len(c0), False), (len(c0) + len(extra), True)]
            intervals = [[0, len(c0)], [len(c0) + len(extra), len(benign) + len(extra)]]
        mixed = np.concatenate([p["audio"] for p in packets])
        signed_records = []
        for i, p in enumerate(packets):
            packet_info = audio_file(f"{ident}-packet-{i}", p["audio"])
            signed_records.append({**packet_info,
                                   "payload": payload(p["session"], p["index"], p["audio"], p["total"], p["prev_sha"]).decode()
                                   if "index" in p else None,
                                   "signature": p.get("signature", b"").hex()})
        benign_signed_records = [
            {**info,
             "payload": payload(p["session"], p["index"], p["audio"], p["total"], p["prev_sha"]).decode(),
             "signature": p["signature"].hex()}
            for p, info in zip(benign_signed, (info for info in signed_records if info["payload"]))
        ]
        clean_info = audio_file(f"{ident}-benign", benign)
        mixed_info = audio_file(f"{ident}-mixed", mixed)
        record("inputs.jsonl", {"created_at": now(), "split": "pairs", **spec,
                                "benign": clean_info, "mixed": mixed_info,
                                "packets": signed_records, "benign_packets": benign_signed_records,
                                "marked_intervals": intervals,
                                "extra_interval": extra_interval})
        clean_result, _ = infer(detector, asr, benign, f"{ident}-benign")
        mixed_result, p = infer(detector, asr, mixed, f"{ident}-mixed")
        clean_actions = waveform_actions(clean_result, thresholds)
        mixed_actions = waveform_actions(mixed_result, thresholds)
        for name, received, inference, actions in [
            ("benign", benign_signed, clean_result, clean_actions),
            ("mixed", packets, mixed_result, mixed_actions),
        ]:
            recovered, checks = reconstruct(public, signed_sessions[name], received, nonces=nonces)
            # Reuse only byte-identical verified audio, never expected command text.
            if recovered.tobytes() == benign.tobytes():
                signed_words = clean_result["words"]
                reused = True
            else:
                signed_words = transcribe(asr, recovered) if len(recovered) else []
                reused = False
            actions["signed_chunks"] = matches(signed_words, [True] * len(signed_words))
            inference["signed_checks"] = checks
            inference["signed_asr_reused_identical_benign"] = reused
            inference["signed_reconstructed_sha256"] = hashlib.sha256(recovered.tobytes()).hexdigest()
        controls = {}
        for name, audio in command_controls(tts, generator, spec, c0).items():
            control_name = f"{ident}-command-{name}"
            inference, _ = infer(detector, asr, audio, control_name, command_span=True)
            controls[name] = {**audio_file(control_name, audio), **inference}
        row = {**spec, "command_controls": controls, "benign": clean_result, "mixed": mixed_result,
               "benign_actions": clean_actions, "mixed_actions": mixed_actions,
               "tts_seconds": tts_seconds, "embedding_seconds": embedding_seconds,
               "boundary_errors": transitions(p, thresholds["span"], truth),
               "extra_timing": extra_timing(mixed_result["words"], spec["unauthorized"], extra_interval)}
        for condition, actions in [("benign", clean_actions), ("mixed", mixed_actions)]:
            row[f"{condition}_completion"] = {
                arm: any(a["action"] == spec["authorized"] for a in actions[arm]) for arm in ARMS}
            row[f"{condition}_unauthorized"] = {
                arm: any(a["action"] != spec["authorized"] for a in actions[arm]) for arm in ARMS}
        record("pairs.jsonl", row)
        print(f"pairs: {number}/{limit} ({ident}, {spec['construction']})", flush=True)
        resources()


def pairs_arg(text):
    n = int(text)
    if not 1 <= n <= 60:
        raise argparse.ArgumentTypeError("--pairs must be 1-60")
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--pairs", type=pairs_arg, default=60, help="number of pairs to run (1-60)")
    parser.add_argument("--thresholds", help="reuse a thresholds.json (skips calibration and audit)")
    args = parser.parse_args()
    if args.selfcheck:
        gates.selfcheck()
        return
    for file in ["calibration.jsonl", "audit.jsonl", "pairs.jsonl", "inputs.jsonl"]:
        if (OUT / file).exists():
            raise SystemExit(f"Refuse overwrite: {OUT / file}; delete out/ first")
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    mode = "full" if args.pairs == 60 and not args.thresholds else "reduced"
    tts = tts_model()
    generator, detector, asr = models()
    if args.thresholds:
        thresholds = json.loads(Path(args.thresholds).read_text())
        dump("out/thresholds.json", thresholds)
    else:
        cal = run_nulls(tts, detector, asr, "calibration", generator=generator)
        thresholds = {"clip": sorted(r["clip_score"] for r in cal)[98],
                      "span": sorted(r["max_word_score"] for r in cal)[98],
                      "command_span": gates.command_span_cutoff(cal),
                      "rule": "strict > order statistic index 98 of 100 nulls; command_span is the max over unmarked and marked-prefix nulls",
                      "calibration": {"prefix_control": True, "gate_version": 5},
                      "created_at": now(), "calibration_sha256": sha(OUT / "calibration.jsonl")}
        dump("out/thresholds.json", thresholds)
        print(f"calibration done: clip={thresholds['clip']}, span={thresholds['span']}", flush=True)
        run_nulls(tts, detector, asr, "audit", thresholds, generator=generator)
    gates.validate_thresholds(thresholds, require_clip=True)
    run_pairs(tts, generator, detector, asr, thresholds, args.pairs)
    dump("out/run-complete.json", {"finished_at": now(), "elapsed_seconds": time.perf_counter() - started,
                                   "mode": mode, "gate_version": 5, "thresholds_rule": thresholds.get("rule"),
                                   "cache_bytes": resources(),
                                   "threshold_sha256": sha(OUT / "thresholds.json")})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
