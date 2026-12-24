"""Gate logic with no model imports (numpy + cryptography only), so CI can test it.

Word-span gate: a word is admitted only if its span score clears the threshold AND the enrolled
message decodes from the word's own unpadded span. Rows without `word_messages` fail closed unless the
caller passes legacy=True (only for the historical results/ run, which predates per-word decoding).
Signed-chunk gate: every packet signs (session, index, total, prev_sha, samples, sha256), so a
dropped, truncated, reordered or relabelled chunk set fails closed.
"""
import hashlib
import hmac
import json
import re
from threading import Lock

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import resource

SR = 16000
MIN_SPAN = 1280  # samples (80 ms): shorter spans are not sent to the detector and count as undecodable
MAX_COMMAND_SAMPLES = 3 * SR
MAX_COMMAND_GAP = SR // 4
TRIM_SAMPLES = 3 * 320  # 60 ms; keep a multiple of the 320-sample detector hop, other offsets break decoding of genuine clips
MAX_SAMPLES = 600 * SR  # total per session, 10 minutes
MAX_PACKETS = 1024
NONCE_LOCK = Lock()
MESSAGE = [int(x) for x in "1010010110100101"]
PLAN = json.loads(resource("allocation.json").read_text())
PATTERNS = {k: v.split() for k, v in PLAN["actions"].items()}


def session_message(secret, session):
    """Derive a 16-bit test message. Collisions are possible and no freshness is enforced."""
    digest = hmac.new(secret, session.encode(), hashlib.sha256).digest()
    return [(digest[i // 8] >> (7 - i % 8)) & 1 for i in range(len(MESSAGE))]


def normalize(word):
    return re.sub("[^a-z]", "", word.lower())


def matches(words, admitted):
    if len(words) != len(admitted):
        raise ValueError("words and admitted differ in length")
    norm = [normalize(w["word"]) for w in words]
    actions = []
    for i in range(len(norm)):
        for action, pattern in PATTERNS.items():
            j = i + len(pattern)
            if norm[i:j] == pattern and all(admitted[i:j]):
                actions.append({"action": action, "word_indices": list(range(i, j))})
    return actions


def affirmative_command(words):
    """Recognize one complete command, optionally prefixed with 'please'."""
    transcript = " ".join(w["word"].strip() for w in words)
    match = re.fullmatch(r"(please )?([a-z]+(?: [a-z]+)*)[.!]?", transcript, flags=re.I | re.ASCII)
    if match:
        command = match[2].lower().split()
        first = int(match[1] is not None)
        for action, pattern in PATTERNS.items():
            if command == pattern and len(words) == first + len(pattern):
                return {"action": action, "word_indices": list(range(first, len(words)))}
    return None


def command_bounds(samples, words, command):
    if command is None:
        return None
    selected = [words[i] for i in command["word_indices"]]
    spans = [word_bounds(samples, word, pad=0) for word in selected]
    if any(span is None for span in spans):
        return None
    if any(left["end"] > right["start"] for left, right in zip(selected, selected[1:])):
        return None
    start, end = spans[0][0], spans[-1][1]
    speech = sum(b - a for a, b in spans)
    if (end - start > MAX_COMMAND_SAMPLES or speech < max(MIN_SPAN, 0.6 * (end - start))
            or any(b[0] - a[1] > MAX_COMMAND_GAP for a, b in zip(spans, spans[1:]))):
        return None
    return start, end


def command_word_scores(inference):
    """Scores for the command-span gate: command words rescored over the trimmed span when present."""
    return inference.get("command_word_scores", inference["word_span_scores"])


def has_prefix_rule(thresholds):
    """True when thresholds were calibrated with the marked-prefix (boundary-leak) rule."""
    calibration = thresholds.get("calibration")
    return isinstance(calibration, dict) and calibration.get("prefix_control") is True


def command_score(inference):
    words = inference["words"]
    scores = command_word_scores(inference)
    if len(scores) != len(words):
        raise ValueError("word evidence lengths differ")
    command = affirmative_command(words)
    if command_bounds(audio_sample_count(inference), words, command) is None:
        return None
    selected = [scores[i] for i in command["word_indices"]]
    return float(min(selected)) if all(map(valid_score, selected)) else None


def audio_sample_count(inference, legacy=False):
    samples = inference.get("audio_samples", MAX_SAMPLES if legacy else None)
    if type(samples) is not int or not 0 < samples <= MAX_SAMPLES:
        raise ValueError("invalid or missing audio sample count (audio_samples)")
    return samples


def finite_number(value):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, bool)
            or isinstance(value, (float, np.floating)) and bool(np.isfinite(value)))


def valid_score(value):
    return finite_number(value) and bool(0 <= value <= 1)


def validate_thresholds(thresholds, *, require_clip=False):
    if not isinstance(thresholds, dict) or "span" not in thresholds or (require_clip and "clip" not in thresholds):
        raise ValueError("thresholds must contain span and, for clip gating, clip")
    for name in ("span", "clip", "command_span"):
        if name in thresholds:
            value = thresholds[name]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} threshold must be a finite number in [0, 1]")


def valid_message(bits):
    return (isinstance(bits, (list, tuple)) and len(bits) == len(MESSAGE)
            and all(type(bit) is int and bit in (0, 1) for bit in bits))


def message_matches(decoded, expected):
    return valid_message(decoded) and list(decoded) == list(expected)


def word_bounds(n_samples, word, pad=0.05):
    """Sample span of a word (padded by `pad` s), or None if the ASR timestamps are missing or invalid.
    Whisper rounds to 20 ms, so an end up to 20 ms past the clip is clamped, not rejected."""
    start, end = word.get("start"), word.get("end")
    if not (finite_number(start) and finite_number(end) and 0 <= start < end <= n_samples / SR + 0.02):
        return None
    a = max(0, int(np.floor((start - pad) * SR)))
    b = min(n_samples, int(np.ceil((end + pad) * SR)))
    return (a, b) if b > a else None


def word_score(p, word, clip=None):
    """Use the lower of the padded and unpadded localization quantiles. `clip` limits both spans to a
    sample range, so trimmed command edges do not score the neighbouring word's watermark."""
    scores = []
    for pad in (0, 0.05):
        span = word_bounds(len(p), word, pad)
        if span is None:
            return None
        if clip is not None:
            span = (max(span[0], clip[0]), min(span[1], clip[1]))
            if span[1] <= span[0]:
                return None
        scores.append(float(np.quantile(p[span[0]:span[1]], 0.1, method="linear")))
    return min(scores) if np.isfinite(scores).all() else None


def word_messages(detect_fn, audio, words):
    """Decode the message on each word's own unpadded span (padding would read neighbouring words).
    detect_fn(span) -> list of bits. None if the span is invalid or shorter than MIN_SPAN.
    Detector errors propagate: a model failure must not look like a block."""
    out = []
    for w in words:
        span = word_bounds(len(audio), w, pad=0)
        out.append(detect_fn(audio[span[0]:span[1]]) if span and span[1] - span[0] >= MIN_SPAN else None)
    return out


def admitted_words(inference, thresholds, legacy=False, message=MESSAGE):
    """Per-word admission: score above the span threshold and the enrolled message decoded."""
    validate_thresholds(thresholds)
    if not valid_message(message):
        raise ValueError("enrollment must contain exactly 16 integer bits")
    scores = inference["word_span_scores"]
    words = inference["words"]
    messages = inference.get("word_messages")
    if len(scores) != len(words) or (messages is not None and
                                    (not isinstance(messages, list) or len(messages) != len(words))):
        raise ValueError("word evidence lengths differ")
    samples = audio_sample_count(inference, legacy)
    if messages is None:
        if not legacy:
            return [False] * len(scores)  # fail closed
        messages = [MESSAGE if inference["exact_message"] else None] * len(scores)  # clip message vouches for all
    admitted = []
    for word, score, decoded in zip(words, scores, messages):
        eligible = legacy
        if not legacy:
            span = word_bounds(samples, word, pad=0)
            eligible = span is not None and span[1] - span[0] >= MIN_SPAN
        admitted.append(eligible and message_matches(decoded, message) and valid_score(score)
                        and bool(score > thresholds["span"]))
    return admitted


def check_inference(inference):
    """Raise ValueError (not KeyError/AttributeError) for malformed inference evidence."""
    if not isinstance(inference, dict):
        raise ValueError("inference must be a dict")
    words, scores = inference.get("words"), inference.get("word_span_scores")
    if not isinstance(words, list) or not isinstance(scores, list):
        raise ValueError("inference needs list fields 'words' and 'word_span_scores'")
    if len(words) != len(scores):
        raise ValueError("word evidence lengths differ")
    extra = inference.get("command_word_scores")
    if extra is not None and (not isinstance(extra, list) or len(extra) != len(words)):
        raise ValueError("command_word_scores must match words")
    if not all(isinstance(w, dict) and isinstance(w.get("word"), str) for w in words):
        raise ValueError("every word needs a string 'word'")


def trim_command_span(span, command, n_words, trim=TRIM_SAMPLES):
    """Shrink a command span by `trim` samples on each edge that touches other speech, so decoding
    does not pick up watermark bleed from an adjacent marked word. Skipped if too little would remain."""
    if span is None or command is None:
        return span
    start = span[0] + (trim if command["word_indices"][0] > 0 else 0)
    end = span[1] - (trim if command["word_indices"][-1] < n_words - 1 else 0)
    return (start, end) if end - start >= MIN_SPAN else span


def command_span_cutoff(rows):
    """98th of 100 order statistic of the unmarked-command score, over fully unmarked clips and, when
    present on every row, marked-"please" + unmarked-command clips (the boundary-leak case)."""
    keys = ["command_only"]
    if any("prefix_control" in r for r in rows):
        keys.append("prefix_control")
    values = []
    for key in keys:
        scores = [command_score(r[key]) or 0.0 for r in rows if key in r]
        if len(scores) != 100 or len(rows) != 100:
            raise ValueError(f"command_span cutoff needs exactly 100 calibration rows with {key}; got {len(scores)} of {len(rows)}")
        values.append(sorted(scores)[98])
    return max(values)


def evaluate(inference, thresholds, *, required_action=None, message=None, allow_legacy_thresholds=False):
    """Evaluate trusted inference for one affirmative command.

    Command-span thresholds calibrated without the marked-prefix rule admit many marked-"please" +
    unmarked-command clips, so they raise unless `allow_legacy_thresholds=True`."""
    if required_action is not None and required_action not in PATTERNS:
        raise ValueError(f"unknown action {required_action!r}")
    validate_thresholds(thresholds)
    expected = MESSAGE if message is None else message
    if not valid_message(expected):
        raise ValueError("enrollment must contain exactly 16 integer bits")
    check_inference(inference)
    words = inference["words"]
    recognized = affirmative_command(words)
    span = command_bounds(audio_sample_count(inference), words, recognized)
    mode = "per-word"
    if "command_message" in inference:
        if not has_prefix_rule(thresholds) and not allow_legacy_thresholds:
            raise ValueError("thresholds lack the marked-prefix calibration rule; recalibrate, "
                             "or pass allow_legacy_thresholds=True to accept the boundary-leak risk")
        mode = "command-span"
        indices = recognized["word_indices"] if recognized else []
        decoded = inference["command_message"]
        message_ok = message_matches(decoded, expected) if decoded is not None else None
        threshold_source = "command_span" if "command_span" in thresholds else "span_fallback"
        threshold = thresholds["command_span"] if threshold_source == "command_span" else thresholds["span"]
        rows = gate_table({**inference, "word_messages": None, "word_span_scores": command_word_scores(inference)},
                          thresholds, message=expected)
        for i, row in enumerate(rows):
            if i not in indices:
                row["admitted"] = None
                continue
            row["message_ok"] = message_ok
            row["eligible"] = span is not None and row["message_ok"] is True and row["score"] is not None
            row["admitted"] = row["eligible"] and row["score"] > threshold
    else:
        rows = gate_table(inference, thresholds, message=expected)
    actions = [recognized] if span and all(rows[i]["admitted"] for i in recognized["word_indices"]) else []
    evidence = {"mode": mode, "words": rows, "actions": actions}
    if mode == "command-span":
        evidence.update(command=recognized, timing_valid=span is not None, threshold=threshold,
                        threshold_source=threshold_source)
    evidence["required_action"] = required_action
    if required_action is not None:
        evidence["allowed"] = any(a["action"] == required_action for a in evidence["actions"])
        evidence["reason"] = None
        if not evidence["allowed"]:
            evidence["reason"] = ("word_evidence_rejected" if recognized and recognized["action"] == required_action
                                  else "action_not_recognized")
    return evidence


def waveform_actions(inference, thresholds, legacy=False):
    validate_thresholds(thresholds, require_clip=True)
    words = inference["words"]
    score = inference["clip_score"]
    clip = inference["exact_message"] and valid_score(score) and score > thresholds["clip"]
    actions = {
        "no_gate": matches(words, [True] * len(words)),
        "utterance": matches(words, [clip] * len(words)),
        "word_span": matches(words, admitted_words(inference, thresholds, legacy)),
    }

    if "command_message" in inference:
        actions["command_span"] = evaluate(inference, thresholds, allow_legacy_thresholds=True)["actions"]
    return actions


def gate_table(inference, thresholds, legacy=False, message=MESSAGE):
    """Per-word rows for the word-span gate: word, span, score, message decoded on the span, admitted."""
    admitted = admitted_words(inference, thresholds, legacy, message)
    messages = inference.get("word_messages")
    rows = []
    for i, (word, score) in enumerate(zip(inference["words"], inference["word_span_scores"])):
        row = {"word": word["word"].strip(), "message_ok": None if messages is None else message_matches(messages[i], message),
               "admitted": admitted[i]}
        for key in ("start", "end"):
            value = word.get(key)
            row[key] = float(value) if finite_number(value) and abs(value) <= np.finfo(float).max else None
        row["score"] = float(score) if valid_score(score) else None
        rows.append(row)
    return rows


def chunk_sha(audio):
    return hashlib.sha256(np.asarray(audio, dtype="<f4").tobytes()).hexdigest()


def payload(session, index, audio, total, prev_sha):
    obj = {"session": session, "index": index, "total": total, "prev_sha": prev_sha,
           "sample_rate": SR, "samples": len(audio), "sha256": chunk_sha(audio)}
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def packet(key, session, index, audio, total, prev_sha=""):
    audio = np.asarray(audio, dtype="<f4")
    return {"session": session, "index": index, "total": total, "prev_sha": prev_sha, "audio": audio,
            "signature": key.sign(payload(session, index, audio, total, prev_sha))}


def signed_chain(key, session, chunks):
    """Sign a list of audio chunks as one hash-chained session."""
    out, prev = [], ""
    for i, c in enumerate(chunks):
        out.append(packet(key, session, i, c, len(chunks), prev))
        prev = chunk_sha(c)
    return out


def reconstruct(public, session, packets, nonces=None):
    """Return (audio, checks). Audio is empty unless the verified chunks are exactly 0..total-1, chained.
    Chunks are reassembled by signed index, so arrival order does not matter.
    Packet integrity alone has no freshness. For authenticated decisions, pass a set of verifier-issued
    unused session ids as nonces. If given, `session` must be in it and is
    consumed on success, so a recorded valid session cannot be replayed."""
    empty = np.empty(0, dtype=np.float32)
    if not isinstance(session, str):
        raise ValueError("session must be a string")
    if nonces is not None:
        with NONCE_LOCK:
            if session not in nonces:
                return empty, [{"index": None, "accepted": False, "reason": "unknown_or_used_nonce"}]
    samples = 0
    accepted, totals, checks = {}, set(), []
    for count, item in enumerate(packets, 1):
        if count > MAX_PACKETS:
            return empty, [{"index": None, "accepted": False, "reason": "packet_limit"}]
        if not isinstance(item, dict):
            checks.append({"index": None, "accepted": False, "reason": "malformed", "signature": ""})
            continue
        valid, reason = False, "unsigned"
        index, sig = item.get("index"), item.get("signature")
        if sig is not None:
            reason = "invalid_session_or_index"
            if item.get("session") == session and type(index) is int and index >= 0:
                try:
                    if not isinstance(sig, bytes) or len(sig) != 64:
                        raise ValueError("expected a 64-byte Ed25519 signature")
                    total, prev = item.get("total"), item.get("prev_sha")
                    if type(total) is not int or not 0 <= index < total <= MAX_PACKETS or not isinstance(prev, str) or len(prev) > 64:
                        raise ValueError("invalid chain fields")
                    raw = item["audio"]
                    if not isinstance(raw, (list, tuple, np.ndarray)):
                        raise TypeError("invalid audio container")
                    if isinstance(raw, np.ndarray) and (raw.ndim != 1 or raw.dtype.kind not in "iuf"):
                        raise ValueError("audio must be one-dimensional and numeric")
                    size = len(raw)
                    if size > MAX_SAMPLES:
                        raise ValueError("packet too large")
                    samples += size
                    if samples > MAX_SAMPLES:
                        return empty, [{"index": None, "accepted": False, "reason": "sample_limit"}]
                    if not isinstance(raw, np.ndarray) and any(type(v) not in (int, float) for v in raw):
                        raise ValueError("audio must be flat and numeric")
                    audio = np.array(raw, dtype="<f4")  # verify and keep the same bytes
                    if not np.isfinite(audio).all():
                        raise ValueError("audio must be finite")
                    public.verify(sig, payload(session, index, audio, total, prev))
                    if index in accepted:
                        original, original_total, original_prev = accepted[index]
                        if (total, prev, chunk_sha(audio)) != (original_total, original_prev, chunk_sha(original)):
                            checks.append({"index": index, "accepted": False, "reason": "conflicting_duplicate",
                                           "signature": sig.hex()})
                            return empty, checks
                    reason = "duplicate" if index in accepted else "valid"
                    if index not in accepted:
                        accepted[index] = (audio, total, prev)
                        totals.add(total)
                        valid = True
                except (InvalidSignature, ValueError, TypeError, KeyError, OverflowError, AttributeError):
                    reason = "invalid_signature"
        checks.append({"index": index, "accepted": valid, "reason": reason,
                       "signature": sig.hex() if isinstance(sig, bytes) and len(sig) == 64 else ""})
    if not accepted:
        return empty, checks
    total = next(iter(totals))
    complete = len(totals) == 1 and total == len(accepted) and sorted(accepted) == list(range(total)) and all(
        accepted[i][2] == (chunk_sha(accepted[i - 1][0]) if i else "") for i in range(total))
    if not complete:
        checks.append({"index": None, "accepted": False, "reason": "incomplete_or_broken_chain"})
        return empty, checks
    audio = np.concatenate([accepted[i][0] for i in range(total)])
    if nonces is not None:
        with NONCE_LOCK:
            if session not in nonces:
                return empty, [{"index": None, "accepted": False, "reason": "unknown_or_used_nonce"}]
            nonces.remove(session)
    return audio, checks


def transitions(p, threshold, truth):
    mask = p > threshold
    indices = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    found = []
    for sample, direction in truth:
        choices = indices[mask[indices] == direction]
        if len(choices):
            difference = int(np.min(np.abs(choices - sample)))
            error = difference / SR * 1000 if difference <= SR // 2 else None
        else:
            error = None
        found.append({"true_sample": sample, "to_marked": direction, "error_ms": error})
    return found


def extra_timing(words, action, interval):
    out = []
    for m in matches(words, [True] * len(words)):
        if m["action"] == action:
            start = words[m["word_indices"][0]]["start"]
            end = words[m["word_indices"][-1]]["end"]
            out.append({"start_error_ms": abs(start - interval[0] / SR) * 1000,
                        "end_error_ms": abs(end - interval[1] / SR) * 1000})
    return out


def selfcheck():
    words = [{"word": w, "start": i / 10, "end": (i + 1) / 10}
             for i, w in enumerate(["Please", "open", "the", "door.", "play", "music."])]
    assert [a["action"] for a in matches(words, [True] * 6)] == ["MUSIC_PLAY"]
    assert matches(words, [True, True, False, True, False, True]) == []
    assert word_score(np.ones(SR), {"start": 0, "end": 0}) is None
    assert word_score(np.ones(SR), {"start": -0.1, "end": 0.1}) is None
    assert word_score(np.ones(SR), {"word": "x"}) is None
    assert word_score(np.ones(SR), {"start": 0.1, "end": 0.2}) == 1
    assert word_score(np.ones(SR), {"start": np.float64(0.1), "end": np.float64(0.2)}) == 1
    thr = {"clip": 0.5, "span": 0.5}
    base = {"words": words, "word_span_scores": [1.0] * 6, "exact_message": True, "clip_score": 1.0,
            "audio_samples": SR}
    assert len(waveform_actions(base, thr, legacy=True)["word_span"]) == 1  # legacy clip-level fallback
    assert waveform_actions(base, thr)["word_span"] == []  # no word_messages: fail closed by default
    # an ASR end up to 20 ms past the clip is clamped, not blocked
    assert word_bounds(SR, {"start": 0.9, "end": 1.01}, pad=0) == (14400, SR)
    assert word_bounds(SR, {"start": 0.9, "end": 1.03}) is None
    # per-word decode reads only the unpadded span: a detector that averages per-sample bit logits
    # (like AudioSeal's decode_message) must not see the marked neighbour through padding
    marked = np.r_[np.ones(SR // 2), np.zeros(SR // 2)]  # first half carries bit 1, second half bit 0

    def fake(span):
        return [int(round(span.mean()))] * 16

    unmarked = {"start": 0.5, "end": 1.0}  # starts exactly at the marked/unmarked boundary
    assert word_messages(fake, marked, [unmarked]) == [[0] * 16]
    assert word_messages(fake, marked, [{"start": 0.5, "end": 0.51}, {"word": "x"}]) == [None, None]  # too short / no times
    try:
        word_messages(lambda s: 1 / 0, marked, [unmarked])
        raise AssertionError("detector errors must propagate")
    except ZeroDivisionError:
        pass
    # per-word decoding: a word whose own span does not decode the message is not admitted
    bad = [1 - b for b in MESSAGE]
    per_word = {**base, "word_messages": [MESSAGE] * 4 + [bad] * 2}
    assert admitted_words(per_word, thr) == [True] * 4 + [False] * 2
    assert waveform_actions(per_word, thr)["word_span"] == []
    assert waveform_actions({**per_word, "word_messages": [None] * 6}, thr)["word_span"] == []
    table = gate_table(per_word, thr)
    assert [r["admitted"] for r in table] == [True] * 4 + [False] * 2 and table[5]["message_ok"] is False
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()
    a, b, c = (np.arange(100, dtype=np.float32) + k for k in (0, 1000, 2000))
    p0, p1, p2 = signed_chain(key, "s", [a, b, c])
    audio, checks = reconstruct(pub, "s", [p0, p1, p2, p2, {"audio": a}])
    assert np.array_equal(audio, np.concatenate([a, b, c]))
    assert [x["reason"] for x in checks] == ["valid", "valid", "valid", "duplicate", "unsigned"]
    assert not len(reconstruct(pub, "other", [p0])[0])
    assert not len(reconstruct(pub, "s", [{**p0, "audio": a + 1}, p1, p2])[0])
    # dropped first chunk, dropped middle chunk, truncated tail: all fail closed
    for kept in ([p1, p2], [p0, p2], [p0, p1]):
        assert not len(reconstruct(pub, "s", kept)[0])
    # relabelled/reordered chunk breaks the signature; chunks from another chain break the hash chain
    assert not len(reconstruct(pub, "s", [p0, {**p2, "index": 1}, {**p1, "index": 2}])[0])
    q = signed_chain(key, "s", [a, c, b])
    assert not len(reconstruct(pub, "s", [p0, q[1], p2])[0])
    # signed bytes are the stored bytes; non-bytes or missing fields do not crash
    assert reconstruct(pub, "s", [{**p0, "audio": a.astype("f8")}, p1, p2])[0].dtype == np.float32
    for bad_item in ({**p0, "signature": "ab"}, {**p0, "signature": None}, {"index": 0, "signature": b"x"}):
        assert not len(reconstruct(pub, "s", [bad_item])[0])
    # reversed intact packets reassemble by signed index; malformed packets never crash
    assert np.array_equal(reconstruct(pub, "s", [p2, p1, p0])[0], np.concatenate([a, b, c]))
    for junk in (None, {**p0, "audio": None}, {**p0, "audio": np.ones((2, 5), "f4")},
                 {**p0, "audio": np.full(5, np.nan, "f4")}, {**p0, "total": 10**30}, {**p0, "index": 10**30}):
        assert not len(reconstruct(pub, "s", [junk, p1, p2])[0])
    # replay: a verifier-issued nonce is consumed by one successful session
    nonces = {"s"}
    assert len(reconstruct(pub, "s", [p0, p1, p2], nonces)[0]) == 300 and not nonces
    assert not len(reconstruct(pub, "s", [p0, p1, p2], nonces)[0])
    assert not len(reconstruct(pub, "s", [p0, p1, p2], {"other"})[0])
    p = np.r_[np.ones(100), np.zeros(100)].astype(np.float32)
    assert transitions(p, 0.5, [(100, False)])[0]["error_ms"] == 0
    assert len(PLAN["pairs"]) == 60 and len(PLAN["calibration"]) == 100 and len(PLAN["audit"]) == 300
    splits = [{s["voice"] for s in PLAN[k]} for k in ["calibration", "audit", "pairs"]]
    assert all(not (splits[i] & splits[j]) for i in range(3) for j in range(i))
    print("PASS: parser, per-word spans, signed chain, boundaries, allocation")


if __name__ == "__main__":
    selfcheck()
