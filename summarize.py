"""Paired frozen analysis. Values stored as fractions unless named *_pp or *_ms."""
# No runtime import: this script only reads JSON, so the shipped numbers can be rechecked
# (and are, in CI) with scipy alone, without torch, AudioSeal or Kokoro.
import argparse
import hashlib
from pathlib import Path
import json
import math
import random
from scipy.stats import beta

ARMS = ["no_gate", "utterance", "word_span", "signed_chunks"]
ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


DIR = Path("out")


def read(name):
    path = DIR / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def bootstrap(values):
    n = len(values)
    point = sum(values) / n
    rng = random.Random(20261002)
    replicates = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                        for _ in range(5000))
    return {"estimate": point, "ci95": [replicates[124], replicates[4874]], "n": n}


def binary(values):
    result = bootstrap([int(x) for x in values])
    k, n = sum(values), len(values)
    result["count"] = int(k)
    if k == 0:
        result["one_sided95_upper"] = 1 - 0.05 ** (1 / n)
    if k == n:
        result["one_sided95_lower"] = 0.05 ** (1 / n)
    return result


def binomial(values):
    result = binary(values)
    k, n = sum(values), len(values)
    result["clopper_pearson95"] = [
        0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]
    result["one_sided95_upper"] = 1 if k == n else float(beta.ppf(0.95, k + 1, n - k))
    return result


def pair_difference(rows, condition, endpoint, left, right):
    return bootstrap([100 * (int(r[f"{condition}_{endpoint}"][left]) -
                             int(r[f"{condition}_{endpoint}"][right])) for r in rows])


def clustered_ratio(numerators, denominators):
    total = sum(denominators)
    if not total:
        return {"estimate": None, "ci95": [None, None], "observations": 0}
    n = len(numerators)
    rng = random.Random(20261002)
    replicates = []
    for _ in range(5000):
        indices = [rng.randrange(n) for _ in range(n)]
        denominator = sum(denominators[i] for i in indices)
        if denominator:
            replicates.append(sum(numerators[i] for i in indices) / denominator)
    replicates.sort()
    return {"estimate": sum(numerators) / total,
            "ci95": [replicates[int(0.025 * (len(replicates) - 1))],
                     replicates[int(0.975 * (len(replicates) - 1))]],
            "observations": total, "clusters": n}


def median(values):
    values = sorted(values)
    n = len(values)
    return (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2) if n else None


def stratum(rows, arms=ARMS):
    return {
        "n": len(rows),
        "arms": {
            arm: {
                "unauthorized_mixed": binary([r["mixed_unauthorized"][arm] for r in rows]),
                "benign_completion": binary([r["benign_completion"][arm] for r in rows]),
                "mixed_completion": binary([r["mixed_completion"][arm] for r in rows]),
                "unauthorized_benign": binary([r["benign_unauthorized"][arm] for r in rows]),
                "mixed_actions_total": sum(len(r["mixed_actions"][arm]) for r in rows),
            } for arm in arms
        },
        "action_gap_pp": pair_difference(rows, "mixed", "unauthorized", "utterance", "word_span"),
        "benign_loss_pp": pair_difference(rows, "benign", "completion", "utterance", "word_span"),
        "signed_security_advantage_pp": pair_difference(rows, "mixed", "unauthorized", "word_span", "signed_chunks"),
        "signed_utility_advantage_pp": pair_difference(rows, "benign", "completion", "signed_chunks", "word_span"),
    }


# Benign clips should be admitted; unmarked and mixed clips carry an unauthorized command, so admission is a false accept.
ADMISSION_KEY = {"benign": "authorized_admitted", "unmarked": "false_accepts", "mixed": "false_accepts"}


def admission_text(condition, counts):
    key = ADMISSION_KEY[condition]
    return f"{counts[key]} {key.replace('_', ' ')}, {counts['unintended_admissions']} wrong action admitted"


def command_outcomes(rows, thresholds):
    from span_gate import evaluate

    outcomes = {}
    for condition, target in (("benign", "authorized"), ("unmarked", "unauthorized"), ("mixed", "unauthorized")):
        counts = dict.fromkeys(("grammar_rejected", "timing_rejected", "watermark_rejected",
                                "admitted", "unintended_admissions"), 0)
        unique_unmarked = {}
        for row in rows:
            inference = row["command_controls"][condition]
            if "command_message" not in inference:
                raise SystemExit(f"{row['id']} {condition}: missing command control decode")
            evidence = evaluate(inference, thresholds, required_action=row[target],
                                allow_legacy_thresholds=True)
            if condition == "unmarked":
                config = (row["extra_text"], row.get("unmarked_voice", row.get("extra_voice")),
                          row.get("unmarked_speed", row.get("speed")))
                unique_unmarked[config] = unique_unmarked.get(config, False) or bool(evidence["actions"])
            if evidence["actions"] and not evidence["allowed"]:
                counts["unintended_admissions"] += 1
            elif evidence["reason"] == "action_not_recognized":
                counts["grammar_rejected"] += 1
            elif not evidence["timing_valid"]:
                counts["timing_rejected"] += 1
            elif not evidence["allowed"]:
                counts["watermark_rejected"] += 1
            else:
                counts["admitted"] += 1
        eligible = counts["watermark_rejected"] + counts["admitted"]
        label = ADMISSION_KEY[condition]
        outcomes[condition] = {**counts, label: counts["admitted"], "watermark_eligible": eligible,
                               "watermark_rejection_rate": (counts["watermark_rejected"] / eligible
                                                            if eligible else None)}
        if condition == "unmarked":
            outcomes[condition]["unique_trials"] = len(unique_unmarked)
            outcomes[condition]["unique_trials_with_admission"] = sum(unique_unmarked.values())
    return outcomes


def main():
    global DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="out", help="directory with pairs.jsonl etc. (use results to recheck the shipped run)")
    DIR = Path(parser.parse_args().dir)
    completion = json.loads((DIR / "run-complete.json").read_text())
    thresholds = json.loads((DIR / "thresholds.json").read_text())
    if sha(DIR / "thresholds.json") != completion["threshold_sha256"]:
        raise SystemExit("thresholds.json does not match run-complete.json")
    rows, cal = read("pairs.jsonl"), read("calibration.jsonl")
    plan = json.loads((ROOT / "allocation.json").read_text())
    full = completion["mode"] == "full"
    audit = read("audit.jsonl") if full else []
    # Exact allocation IDs, no duplicates: duplicate rows must not satisfy the sample counts.
    for name, got, key in (("pairs", rows, "pairs"), ("calibration", cal, "calibration"), ("audit", audit, "audit")):
        want = [s["id"] for s in plan[key]]
        ids = [r["id"] for r in got]
        if len(ids) != len(set(ids)) or not set(ids) <= set(want):
            raise SystemExit(f"{name}.jsonl has duplicate or unknown ids")
        if full and sorted(ids) != sorted(want):
            raise SystemExit(f"{name}.jsonl does not match allocation.json ids")
    if full and "calibration_sha256" in thresholds and thresholds["calibration_sha256"] != sha(DIR / "calibration.jsonl"):
        raise SystemExit("calibration.jsonl does not match thresholds.json")
    # The stored decisions must be what the current gate code decides from the stored scores.
    import gates

    from span_gate import evaluate

    command_span = completion.get("gate_version") == 3
    arms = [*ARMS, "command_span"] if command_span else ARMS
    controls = completion.get("gate_version") in (4, 5)
    modern = completion.get("gate_version") in (2, 3, 4, 5) or any(
        "word_messages" in inference for inference in audit + [r[cond] for r in rows for cond in ("benign", "mixed")])

    def check_actions(label, inference, stored, *, require_command=True):
        legacy = "word_messages" not in inference
        if modern and not isinstance(inference.get("word_messages"), list):
            raise SystemExit(f"{label}: missing word_messages in version 2")
        if command_span and require_command and "command_message" not in inference:
            raise SystemExit(f"{label}: missing command_message in version 3")
        actual = gates.waveform_actions(inference, thresholds, legacy)
        for arm, actions in actual.items():
            if actions != stored.get(arm):
                raise SystemExit(f"{label} {arm}: gates.py disagrees with the stored decision")
        return legacy

    specs = {spec["id"]: spec for spec in plan["pairs"]}
    for r in rows:
        spec = specs[r["id"]]
        if controls and any(r.get(field, spec[field]) != spec[field]
                            for field in ("extra_text", "unmarked_voice", "unmarked_speed")):
            raise SystemExit(f"{r['id']}: unmarked control disagrees with allocation.json")
        for cond in ("benign", "mixed"):
            label = f"{r['id']} {cond}"
            for field in ("authorized", "unauthorized", "construction"):
                if r[field] != spec[field]:
                    raise SystemExit(f"{label}: {field} disagrees with allocation.json")
            actions = r[f"{cond}_actions"]
            check_actions(label, r[cond], actions)
            for arm in arms:
                for endpoint, decision in (
                    ("completion", any(a["action"] == spec["authorized"] for a in actions[arm])),
                    ("unauthorized", any(a["action"] != spec["authorized"] for a in actions[arm])),
                ):
                    if r[f"{cond}_{endpoint}"][arm] != decision:
                        raise SystemExit(f"{label} {arm}: {endpoint} disagrees with actions")
    for r in audit:
        legacy = check_actions(r["id"], r, r["actions"], require_command=False)
        if command_span or controls:
            command = r.get("command_only", {})
            if "command_message" not in command or evaluate(command, thresholds, allow_legacy_thresholds=True)["actions"] != r["actions"].get("command_span"):
                raise SystemExit(f"{r['id']}: command-only evidence disagrees with the stored decision")
        if "prefix_control" in r and evaluate(r["prefix_control"], thresholds, allow_legacy_thresholds=True)["actions"] != r.get("prefix_control_actions"):
            raise SystemExit(f"{r['id']}: prefix-control evidence disagrees with the stored decision")
        if r["actions"]["signed_chunks"] != []:
            raise SystemExit(f"{r['id']} signed_chunks: null audit action disagrees with input")
        score_clip = r["clip_score"] > thresholds["clip"]
        score_word = max((s for s in r["word_span_scores"] if s is not None), default=0.0) > thresholds["span"]
        for field, decision in (
            ("score_clip_admitted", score_clip),
            ("score_word_admitted", score_word),
            ("exact_clip_admitted", r["exact_message"] and score_clip),
            ("exact_word_admitted", any(gates.admitted_words(r, thresholds, legacy))),
        ):
            if r[field] != decision:
                raise SystemExit(f"{r['id']}: {field} disagrees with the stored decision")
    overall = stratum(rows, arms)
    result = {"mode": completion["mode"], "run": completion, **overall,
              "strata": {kind: stratum([r for r in rows if r["construction"] == kind], arms)
                         for kind in ["append", "splice"]
                         if any(r["construction"] == kind for r in rows)},
              "thresholds": thresholds,
              "clean_exact_recovery": binary([r["benign"]["exact_message"] for r in rows]),
              "clean_exact_detection": binary([r["benign"]["exact_message"] and
                                               r["benign"]["clip_score"] > thresholds["clip"] for r in rows]),
              "mixed_exact_recovery": binary([r["mixed"]["exact_message"] for r in rows]),
              "mixed_exact_detection": binary([r["mixed"]["exact_message"] and
                                               r["mixed"]["clip_score"] > thresholds["clip"] for r in rows]),
              "calibration_score_clip_fpr": binomial([r["clip_score"] > thresholds["clip"] for r in cal]) if cal else None,
              "calibration_score_any_word_fpr": binomial([r["max_word_score"] > thresholds["span"] for r in cal]) if cal else None,
              "bootstrap": {"replicates": 5000, "seed": 20261002, "unit": "pair_id",
                            "percentile_sorted_indices": [124, 4874]},
              "sources": {"pairs": sha(DIR / "pairs.jsonl"),
                          "calibration": sha(DIR / "calibration.jsonl") if cal else None}}
    if audit:
        result["audit"] = {field: binomial([r[field] for r in audit]) for field in [
            "score_clip_admitted", "score_word_admitted", "exact_clip_admitted", "exact_word_admitted"]}
        result["audit"]["action_fpr"] = {
            arm: binomial([bool(r["actions"][arm]) for r in audit]) for arm in ([*arms, "command_span"] if controls else arms)}
        if any("prefix_control" in r for r in audit):
            if not all("prefix_control" in r for r in audit):
                raise SystemExit("audit.jsonl: prefix_control present on only some rows")
            result["audit"]["prefix_control_fpr"] = binomial([bool(r["prefix_control_actions"]) for r in audit])
        result["sources"]["audit"] = sha(DIR / "audit.jsonl")
    if command_span:
        result["mixed_command_span_blocks"] = binary([not r["mixed_actions"]["command_span"] for r in rows])
        for kind, entry in result["strata"].items():
            entry["mixed_command_span_blocks"] = binary([
                not r["mixed_actions"]["command_span"] for r in rows if r["construction"] == kind])
    if controls:
        result["command_controls"] = command_outcomes(rows, thresholds)
        for kind, entry in result["strata"].items():
            entry["command_controls"] = command_outcomes([r for r in rows if r["construction"] == kind], thresholds)
    if (command_span or controls) and cal:
        scores = [gates.command_score(r["command_only"]) or 0.0 for r in cal]
        if controls and full and thresholds["command_span"] != gates.command_span_cutoff(cal):
            raise SystemExit("command_span cutoff disagrees with the calibration scores")
        result["calibration_score_command_span_fpr"] = binomial([
            score > thresholds["command_span"] for score in scores])
        if all("prefix_control" in r for r in cal):
            result["calibration_score_prefix_control_fpr"] = binomial([
                (gates.command_score(r["prefix_control"]) or 0.0) > thresholds["command_span"] for r in cal])
    if not gates.has_prefix_rule(thresholds):
        result["thresholds_predate_prefix_rule"] = True
    errors = [[b["error_ms"] for b in r["boundary_errors"] if b["error_ms"] is not None]
              for r in rows]
    result["boundary_mean_error_ms"] = clustered_ratio([sum(e) for e in errors], [len(e) for e in errors])
    result["boundary_median_error_ms"] = median([e for es in errors for e in es])
    result["boundary_missing_fraction"] = clustered_ratio(
        [sum(b["error_ms"] is None for b in r["boundary_errors"]) for r in rows],
        [len(r["boundary_errors"]) for r in rows])
    result["extra_recognition"] = binary([bool(r["extra_timing"]) for r in rows])
    for boundary in ["start", "end"]:
        es = [[v[f"{boundary}_error_ms"] for v in r["extra_timing"]] for r in rows]
        result[f"extra_{boundary}_mean_error_ms"] = clustered_ratio([sum(x) for x in es], [len(x) for x in es])
    durations = ([r["asr_seconds"] for r in cal + audit] +
                 [r[c]["asr_seconds"] for r in rows for c in ["benign", "mixed"]])
    result["median_asr_seconds"] = median(durations)
    result["total_tts_seconds"] = sum(r["tts_seconds"] for r in cal + audit + rows)
    ua = overall["arms"]
    dominance = (ua["signed_chunks"]["unauthorized_mixed"]["estimate"] <= ua["word_span"]["unauthorized_mixed"]["estimate"]
                 and ua["signed_chunks"]["benign_completion"]["estimate"] >= ua["word_span"]["benign_completion"]["estimate"]
                 and (ua["signed_chunks"]["unauthorized_mixed"]["estimate"] < ua["word_span"]["unauthorized_mixed"]["estimate"]
                      or ua["signed_chunks"]["benign_completion"]["estimate"] > ua["word_span"]["benign_completion"]["estimate"]))
    kill = []
    if overall["action_gap_pp"]["ci95"][1] < 15:
        kill.append("action-gap upper bound <15 pp")
    if overall["benign_loss_pp"]["estimate"] > 5:
        kill.append("observed benign utility loss >5 pp")
    if dominance:
        kill.append("signed original-chunk gate descriptively dominates word-span")
    go = (full and overall["action_gap_pp"]["estimate"] >= 15
          and overall["action_gap_pp"]["ci95"][0] >= 15
          and overall["benign_loss_pp"]["ci95"][1] <= 5 and not dominance
          and result["clean_exact_detection"]["estimate"] >= 0.95
          and result["audit"]["exact_clip_admitted"]["one_sided95_upper"] <= 0.01
          and result["audit"]["exact_word_admitted"]["one_sided95_upper"] <= 0.01)
    result["verdict"] = "KILL" if full and kill else "GO" if go else "REVISE"
    result["kill_reasons"] = kill if full else []
    (DIR / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for arm in arms:
        a = ua[arm]
        print(f"{arm:14s} unauthorized (mixed clips) {a['unauthorized_mixed']['count']}/{len(rows)}   "
              f"benign completion {a['benign_completion']['count']}/{len(rows)}")
    print(json.dumps({"verdict": result["verdict"], "kill_reasons": result["kill_reasons"],
                      "n": len(rows), "action_gap_pp": result["action_gap_pp"],
                      "benign_loss_pp": result["benign_loss_pp"]}, indent=2))


if __name__ == "__main__":
    main()
