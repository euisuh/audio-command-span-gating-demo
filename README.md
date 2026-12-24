# Audio command-span gating demo

[![ci](https://github.com/euisuh/audio-command-span-gating-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/euisuh/audio-command-span-gating-demo/actions/workflows/ci.yml)

A voice agent can check the audio behind each recognized command word before acting. This demo compares an AudioSeal watermark check with clip-wide and signed-chunk checks on synthetic speech. Replay a saved example without downloading models.

```sh
pip install '.[light]'
span-gate --replay P022
```

In that clip-level replay, the marked `MUSIC_STOP` command is admitted and the unmarked `DOOR_CLOSE` command is blocked. The table below identifies which rule produced each result.

## Try the live command gate

With the full install, `span-gate --synth P022` synthesizes and marks one command locally. Use `span-gate clip.wav` for your own audio. Input must have one or two channels, a sample rate from 8 to 48 kHz, and a duration of at most 120 seconds.

The live gate accepts a single complete listed command, optionally prefixed with “please” and followed by a period or exclamation mark. Negation, questions and extra words reject the utterance. Command words need ordered, non-overlapping timestamps. An end timestamp up to 20 ms past the clip is clamped. Command timing must cover at least 80 ms of ASR word spans, fill at least 60% of the total span, fit within three seconds and have no gap longer than 250 ms. The detector decodes the enrolled message once on the unpadded command span. Each command word still needs a passing localization score, using the lower of the 10th percentiles with and without 50 ms padding.

A voice-agent wrapper can use `span-gate clip.wav --json --require-action MUSIC_STOP`. Exit status 0 admits the action, status 3 declines it, and status 2 indicates an input, usage, model-loading or threshold error. With `--require-action`, thresholds without the marked-prefix calibration rule (the shipped v4 file) exit 2 unless you pass `--allow-legacy-thresholds`, because they admit about 30% of marked-"please" + unmarked-command clips; `--synth ID --prefix-only` builds that clip live. Any nonzero exit means do not act. The JSON supplies timestamps, localization scores, admission verdicts and the word indices supporting each action. Command-span JSON identifies the cutoff as `command_span` or `span_fallback` in `threshold_source`. The CLI warns on stderr when a command-span run uses the historical cutoff or thresholds calibrated before the marked-prefix rule. `span_gate.gate_action(path, action, thresholds, message=None)` returns the same allow/deny as a boolean for use as an agent tool-call guard (exceptions mean do not act). It raises on thresholds without the marked-prefix rule, including the shipped v4 default, unless you pass `allow_legacy_thresholds=True`. Freshness: without `message=gates.session_message(secret, session_id)` the gate checks the fixed enrollment message, so any recording of a genuine marked command is admitted again. For live audio, mark the TTS with the same message (`runtime.mark(generator, audio, message)`), and on the CLI pass `--session-id ID` with the secret in env `SPAN_GATE_SESSION_KEY`. The verifier must issue session ids and never reuse one, and a 16-bit message can collide; a streaming or MCP wrapper is not built. On live output, `message_ok` on each command word refers to the shared span decode. The gate sets `eligible` for command words whose timing, message and score are valid before applying the cutoff. A prefix such as “please” has a null admission verdict. Modern `--replay` with `--require-action` applies the same complete-command rule to stored evidence.

```python
import json
from pathlib import Path
from span_gate import evaluate, infer_clip

thresholds = json.loads(Path("results/v4/thresholds.json").read_text())
# The shipped v4 file predates the marked-prefix calibration rule, so evaluate() raises ValueError on it.
# Recalibrate (pilot.py writes "calibration": {"prefix_control": true}) or pass allow_legacy_thresholds=True.
verdict = evaluate(infer_clip("clip.wav"), thresholds, required_action="MUSIC_STOP", allow_legacy_thresholds=True)
if verdict["allowed"]:
    print(verdict["actions"])
```

Callers supplying their own trusted inference must provide `audio_samples` at 16 kHz, ASR `words`, `word_span_scores` and `command_message` (decoded bits or null). The library raises `ValueError` on malformed audio. A decline reports `action_not_recognized` or `word_evidence_rejected`.

## Explore evidence

Open [the evidence explorer](docs/explorer.html) in a browser and load the output of `span-gate --replay P022 --json > evidence.json` or a live run. Load the corresponding audio file to see its waveform and follow the transcript during playback. Select a word to seek to its start. With command-span JSON from a live run or `--synth`, the explorer overlays word localization scores on the waveform. Adjust the threshold to preview admission and download the preview with its source evidence. Files are processed locally in the browser.

## Command-only comparison and channel robustness

Run `python compare_benign.py` after the full setup. The benchmark crosses 10 commands, two voices and three speeds, for 60 distinct synthesis configurations. Both decode rules use the same marked audio, ASR words and affirmative grammar. The default uses the shipped v4 calibration for both rules. Pass `--thresholds out/thresholds.json` to use a fresh pilot calibration.

The earlier arm64 macOS run completed 15/60 per-word trials and 60/60 command-span trials. Those trials contain 18 distinct command, voice and speed configurations, with completion of 4/18 and 18/18, respectively. The raw results cover benign completion on that earlier allocation. [Paired results](results/benign-comparison.json)

With FFmpeg installed, run `python compare_benign.py --codecs > codec-comparison.json` for clean, MP3 64 kbit/s and Opus 16 kbit/s comparisons. The JSON includes clip-level completion, false-reject and false-accept counts with binomial intervals. The unmarked controls use the same source speech. Localization survival is reported as passing command words out of the words in correctly recognized commands.

Run `python compare_benign.py --room-ir room.wav > room-comparison.json` to compare the same clean and reverberant synthetic trials. Supply a mono 16 kHz WAV of up to two seconds. The benchmark normalizes the impulse response to unit energy, preserves the convolution tail and scales down output peaks above full scale. It records the response file's SHA-256 and reports completion and unmarked admission counts for both conditions. This is an offline simulation.

Run `python pilot.py` and `python summarize.py` to measure the live gate. Fresh runs calibrate the command-span cutoff on 100 unmarked command-only clips and audit it on 300 nulls with disjoint voices. The live gate defaults to the bundled v4 calibration. The pilot and FFmpeg/noise benchmark report separate command-only controls: a marked command segment, a complete unmarked command, and a marked “please” followed by unmarked command words. The summaries count grammar, timing and watermark rejections, authorized admissions (benign clips), false accepts (unmarked and mixed clips) and wrong-action admissions. Unmarked controls cover 60 distinct command, voice and speed combinations. The summaries report the number of distinct configurations that admitted any action. Only clips that recognize the intended action and pass timing enter the watermark rejection denominator. The historical tables use the original benchmark grammar. In the codec/noise attack table the spliced pairs are gated only by `no_gate`, `utterance` and `word_span`; the live command-span gate's evidence there comes from the separate command-only controls, not the spliced pairs. [V4 protocol and reproduction](results/v4/README.md)

The calibrated cutoff was `0.0003451654`, with 0/300 command-span admissions in the held-out unmarked audit (95% interval 0–1.2%). **That audit is the easy case.** In the v4 mixed control (marked “please”, unmarked command words) the same cutoff admits 15 of 50 parseable clips with no attack and 36 of 56 after the MP3 round trip, because watermark bleed and loose word timestamps lift the command words above a cutoff calibrated on fully unmarked speech. Source changes since v4: fresh calibration takes the maximum of the unmarked and marked-prefix cutoffs (`gates.command_span_cutoff`, shared by `pilot.py` and `summarize.py`), and the audit now also runs marked-prefix controls (`audit.prefix_control_fpr` in the summary). Command-span decoding and scoring both trim 60 ms from the first or last command word when that word's index has a neighbour in the transcript (`trim_command_span`, `word_score(clip=...)`). The trim is by word index, not measured adjacency, and it does not fix loose ASR timestamps. Fresh runs write `gate_version` 5 and copy the thresholds' `rule` into `run-complete.json`; `summarize.py` sets `thresholds_predate_prefix_rule` when the rule is missing and reports `calibration_score_prefix_control_fpr` when every calibration row has a prefix control. Trimmed command-word scores are stored as `command_word_scores`, separate from the untrimmed `word_span_scores` the per-word gate uses. The shipped v4 numbers and `results/v4/thresholds.json` predate all of this and have not been regenerated (needs the full model stack): the CLI prints a stderr warning whenever the thresholds' `rule` lacks the marked-prefix clause. Rerun `python pilot.py` and `python attack.py` to measure the effect, and treat v4 thresholds as admitting roughly 30% of mixed controls. [V4 audit and calibration](results/v4/summary.json)

In the codec/noise experiment, the clean controls yielded 60/60 marked completions, 0/60 fully unmarked admissions and 15/60 admissions when only the polite prefix was marked. MP3 preserved 60/60 marked completions and raised admissions in the marked-prefix control to 36/60. Opus yielded 37/60 marked completions and 0/60 marked-prefix admissions. [V4 per-transform results](results/v4/attack-table.md)

Replay a measured command control without models using `span-gate --replay P022 --replay-dir results/v4 --condition command-benign --json`. Use `command-mixed` or `command-unmarked` to inspect the other controls; `command-*` replays read `results/v4` by default, including from an installed wheel. Inspection prints a warning on legacy thresholds; add `--require-action` to enforce.


## What the historical experiment shows

![Per-word span scores on one spliced mixed clip: the injected command's words fall below the span threshold and are blocked](docs/figure.svg)

Figure: [plot.py](plot.py) from [results/pairs.jsonl](results/pairs.jsonl), regenerated and checked in CI. Model-free replay of the historical decisions uses `python span_gate.py --replay P022` with the light dependencies.

Setup: a voice agent receives audio in which a genuinely watermarked command ("Please turn lights on.") is followed by, or has inserted next to it, an unmarked command ("Please open door."). Actions are only entries in a local JSON log; nothing is executed.

- Utterance-level gate: accepts the whole clip if it carries a valid AudioSeal mark. The unmarked adjacent command goes through in 60/60 mixed clips.
- Word-span gate: joins ASR word timestamps (faster-whisper) with AudioSeal's sample-level localization and only acts on words whose span is marked. The unmarked command is acted on in 0/60 mixed clips (blocked in 60/60), and the genuine command still completes in 60/60 benign clips (0 points of benign loss).
- Signed original-chunk gate (a stronger baseline that uses authenticated packet boundaries, Ed25519): also 0/60 and 60/60. It ties the word-span gate, so this demo shows no advantage over it.

Source for every number above: [results/summary.json](results/summary.json) (arms table), [results/pairs.jsonl](results/pairs.jsonl) (per-pair raw outcomes).

## What it is not

- The 100-point gap between the utterance gate and the word-span gate is largely by construction. The extra command is fixed, unmarked synthetic audio placed at a fixed phrase boundary, and the utterance gate is defined to look at one clip-level verdict. The gap measures what each gate is defined to check, not a vulnerability found against a real system. The original pilot tried no adaptive attacker, removal, transplantation, forging, or detector optimisation ([docs/PROTOCOL.md](docs/PROTOCOL.md), Scope section). A later removal-attack arm (below) adds simple, non-optimised noise and codec transforms; forging and detector optimisation are still untested.
- The waveform marker is a public, fixed 16-bit value. Recorded marked words can still clear the waveform gate after rearrangement. The optional expected-message argument exists for controlled tests. A 16-bit match provides no authentication or replay protection.
- Scope is synthetic text-to-speech with preset Kokoro voices, a fixed set of ten enumerated commands, and a simple exact-word-sequence parser. Distinct voice presets are not verified distinct human speakers. No real channel capture. Codec effects are tested through offline FFmpeg round trips ([docs/PROTOCOL.md](docs/PROTOCOL.md); original risk notes in [docs/NOVELTY.md](docs/NOVELTY.md)).
- "Authorized" means the clip carries one enrolled 16-bit AudioSeal message. This assumes an attacker cannot use the embedder; public AudioSeal marks are not cryptographic speaker authentication ([docs/NOVELTY.md](docs/NOVELTY.md)).
- The fixed message supplies no session, position, or word-order binding. The waveform gate accepts rearranged marked speech whenever ASR recognizes a listed command and the shared message and each word’s localization score pass. The signed-chunk gate verifies the original positions and sequence of its chunks.
- ASR assigns the timestamps used to locate each word. Alignment errors can shift a short word's span into adjacent marked speech. The live gate requires both padded and unpadded localization scores to clear the threshold and checks the unpadded command span length. This still depends on ASR alignment.
- The signed baseline uses authenticated transport packets (each signs session, index, chunk count and the previous chunk's hash, so dropped, truncated or reordered chunk sets fail closed; the shipped run's packets predate the count and hash fields), so it is not a waveform-only defense and is not a reproduction of MerkleSpeech ([docs/PROTOCOL.md](docs/PROTOCOL.md), arms section).
- 60 pairs is small. The zero-harm count has an exact one-sided 95% upper bound of 4.87% under independent trials ([results/summary.json](results/summary.json)).

## Prior art this repeats

The ideas are established. Use these, not this repo, as the references:

- AudioSeal, sample-level localized watermark detection with a 16-bit message: [arXiv 2401.17264](https://arxiv.org/abs/2401.17264), code [facebookresearch/audioseal](https://github.com/facebookresearch/audioseal).
- MerkleSpeech, signed chunk commitments and splice-aware provenance: [arXiv 2602.10166](https://arxiv.org/abs/2602.10166).
- SpeechVerifier, speech tampering and splicing detection with embedded fingerprints: [arXiv 2505.23821](https://arxiv.org/abs/2505.23821).
- PartialSpoof, utterance and segment-level detection of partially fake audio: [github.com/nii-yamagishilab/PartialSpoof](https://github.com/nii-yamagishilab/PartialSpoof).
- Luong et al., threshold-dependent partial-fake localization and out-of-domain behavior: [arXiv 2507.03468](https://arxiv.org/abs/2507.03468).
- Voice-command injection and defense: [Roy et al., NSDI 2018](https://www.usenix.org/conference/nsdi18/presentation/roy).

The novelty read written when the pilot was run is [docs/NOVELTY.md](docs/NOVELTY.md), with the twelve dated searches in [docs/search-log.json](docs/search-log.json). It rates the idea partly occupied and global novelty unverified. A search found no identical experiment, which is a bounded observation, not proof of absence.

## Legacy results (full run, 21.3 minutes on CPU)

Source: [results/summary.json](results/summary.json), regenerated by `python summarize.py --dir results`. Run time from [results/run-complete.json](results/run-complete.json).

| Arm | Unauthorized actions, 60 mixed clips | Authorized command completed, 60 benign clips |
|---|---:|---:|
| No gate | 60/60 | 60/60 |
| Utterance gate | 60/60 | 60/60 |
| Word-span gate with clip-level message | 0/60 | 60/60 |
| Signed original chunks | 0/60 | 60/60 |

30 pairs append the extra command and 30 insert it at a phrase boundary; both strata show the same pattern. Intervals are degenerate at 0 or 100 and say little; use the 4.87% bound above.

Null (no-watermark) clips, voices disjoint from the pairs ([results/summary.json](results/summary.json), `audit` and `calibration_*` keys; raw rows in [results/audit.jsonl](results/audit.jsonl) and [results/calibration.jsonl](results/calibration.jsonl)):

| Measure on 300 unmarked audit clips | False accepts |
|---|---:|
| Score-only clip admission (threshold set for 1% on 100 calibration clips) | 1/300 |
| Score-only, any word admitted | 18/300 (6.00%) |
| Exact enrolled-message required, clip level | 0/300 |
| Exact enrolled-message required, word level (shipped run: clip-level message, per-word score) | 0/300 |
| Parser actions after word-span gating | 0/300 |

The historical run required one clip-level message decode plus a score for each word. Version-2 pilot rows carry each word’s own unpadded message decode. Version-3 rows also carry the unpadded command-span decode for the live rule.

CI re-derives the three waveform arms and their pair and audit outcomes from shipped scores. The signed pair arm lacks packet evidence in the shipped data. The historical removal log lacks inference evidence, so CI verifies its coverage and regenerates its table from stored decisions.

So score-only span localization calibrated at 1% did not hold 1% on unseen voices, while requiring the exact enrolled message did. The 0/300 has a one-sided 95% upper bound of 0.994% under independent trials ([results/summary.json](results/summary.json)).

Timing diagnostic: AudioSeal watermark on/off transitions land a mean of 109.8 ms from the true splice points (95% interval 94.3 to 127.0), 90/90 matched within 500 ms. Nearest-transition matching is optimistic and this is not hand-labeled word-boundary accuracy ([results/summary.json](results/summary.json), `boundary_*` keys; definition in [docs/PROTOCOL.md](docs/PROTOCOL.md)).

The original pilot's frozen decision rule labelled this "GO, conditional synthetic prototype, no demonstrated advantage over signed chunks" ([results/summary.json](results/summary.json), `verdict`). That label is about the pilot's own thresholds, not about novelty or deployment.

## Historical removal-attack arm (noise and codec round trips)

Same synthetic Kokoro speech, same 60 pairs, same shipped thresholds ([results/thresholds.json](results/thresholds.json)); the scope limits above apply unchanged. Run on 2026-12-03 with `python attack.py` (10.3 minutes on CPU, two threads, ffmpeg 9.0.2), summarised by `python attack.py --summarize results`. Sources: [results/attack-summary.json](results/attack-summary.json) (counts and Clopper-Pearson intervals), [results/attack.jsonl](results/attack.jsonl) (per-pair rows), [results/attack-table.md](results/attack-table.md) (all three gates).

The attacker applies one transform to the whole received waveform, benign or mixed, before the gate: white Gaussian noise at 30, 20 or 10 dB SNR (seeded), or an ffmpeg round trip through MP3 64 kbit/s or Opus 16 kbit/s. None of these is optimised against the detector, so this is a weak attacker, not an adaptive one in the strong sense. The signed-chunk arm is not rerun: any sample change breaks its Ed25519 packet signatures, so it fails closed by construction.

Legacy word-span gate with clip-level message, 60 mixed and 60 benign clips per row:

| Transform | Injected command acted on (mixed) | Blocked, of clips where ASR still parsed the injected command | Authorized command completed (benign) | Exact enrolled message on benign clip |
|---|---:|---:|---:|---:|
| none | 0/60 | 60/60 | 60/60 | 60/60 |
| noise 30 dB | 0/60 | 52/52 | 49/60 | 49/60 |
| noise 20 dB | 1/60 | 32/33 | 8/60 | 15/60 |
| noise 10 dB | 0/60 | 18/18 | 0/60 | 1/60 |
| MP3 64k | 0/60 | 60/60 | 60/60 | 60/60 |
| Opus 16k | 4/60 (6.7%, 95% CI 1.8 to 16.2%) | 55/59 | 60/60 | 60/60 |

Detection rate here means the word-span gate blocked the injected command, counted only over clips where ASR still parsed it (the third column), so ASR failures are not credited to the gate: 100% with no transform, 52/52 at 30 dB, 32/33 (97%) at 20 dB, 18/18 at 10 dB, 60/60 under MP3 64k and 55/59 (93%) under Opus 16k.

What this shows:

- The untransformed row reproduces the original 0/60 and 60/60.
- Opus 16k let the injected command through in 4/60 mixed clips (P005, P027, P045, P049; three appended, one spliced). The detector still read the exact enrolled message, and the codec raised scores on the unmarked words above the very low calibrated span threshold (0.0021). So a codec round trip, which a real voice channel may apply anyway, partly defeats the word-span gate here. Noise at 20 dB gave one more such case (P005).
- Noise mostly removes the watermark rather than spreading it: the gate then fails closed. That blocks injections but also blocks the genuine command (benign completion 49/60 at 30 dB, 8/60 at 20 dB, 0/60 at 10 dB). This is a denial of service, not a bypass.
- Noise also hides words from ASR: at 10 dB the injected command was parsed at all in only 18/60 clips, so "0/60 acted on" there is mostly ASR failure. The "blocked, of parsed" column separates the two.
- Utterance-gate rows are in [results/attack-table.md](results/attack-table.md); it still acts on the injected command whenever the watermark survives (60/60 under MP3, 59/60 under Opus).

These are 60 pairs of synthetic speech with one detector and one fixed threshold. They are not a robustness claim for AudioSeal or any deployed system.

## Limits of the signed-chunk arm

Packets are reassembled by signed index, so arrival order does not matter; dropped, truncated, relabelled or foreign-chain chunks fail closed. `reconstruct(..., nonces=set)` rejects unknown or already-used session ids, so a recorded session cannot be replayed once the verifier issues random nonces and passes them in. Fresh pilot runs use separate random verifier-issued identifiers for benign and mixed inputs and consume each on verification. The archived run used pair IDs and had no freshness check. Applications making authenticated decisions must supply a verifier-owned set of single-use identifiers. Verification accepts at most 1,024 packets and 10 minutes of sample data per session. Signed audio must be finite and one-dimensional. Within one verifier process, concurrent calls sharing the same nonce set can consume a nonce only once.

## Pinned versions and licences

Python 3.14.7 on arm64 macOS, CPU only, two threads. All pins are in [requirements.txt](requirements.txt); the ones that matter: audioseal 0.2.0, torch 2.14.1, faster-whisper 1.2.1, ctranslate2 4.8.2, kokoro-onnx 0.4.7, onnxruntime 1.30.0, numpy 2.5.3, scipy 1.18.1, cryptography 50.0.2. Other platforms or Python versions may need different pins and were not tested.

Models are downloaded separately. The runtime pins the AudioSeal and Whisper revisions and checks SHA-256 on the downloaded or cached files before loading them. The Kokoro fetch script checks both assets before installing them in the cache.

| Component | Used for | Licence (from the upstream pages linked) |
|---|---|---|
| [AudioSeal](https://github.com/facebookresearch/audioseal) code and `audioseal_wm_16bits` / `audioseal_detector_16bits` weights | watermark embed and sample-level detection | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with [Systran/faster-whisper-tiny](https://huggingface.co/Systran/faster-whisper-tiny) (Whisper tiny, int8) | ASR word timestamps | MIT (code, converted model; [OpenAI Whisper](https://github.com/openai/whisper) is MIT) |
| [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) runtime and [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0 model files | text-to-speech, voices af_bella, am_adam, af_nicole, am_michael, af_sarah, am_fenrir, bf_emma, bm_george | runtime MIT, model Apache-2.0 |

The licences were recorded from those pages during the original pilot; check them again before redistributing weights or generated audio. This repo ships no weights and no audio. Its own code is MIT ([LICENSE](LICENSE)).

## Reproduce

Needs about 3 GB of disk for the venv, weights and cache, network access for the first run, and `ffmpeg` on the PATH for `attack.py` (not needed for `pilot.py`).

No models needed (numpy, scipy, cryptography, pytest; Python 3.12 to 3.14):

```sh
pip install -r requirements-light.txt
python span_gate.py --replay P022 --json  # legacy replay evidence as one JSON object
python -m pytest -q test_gates.py      # gate logic, replay, and the shipped-data recheck
```

Full install on Python 3.12 or newer from a checkout:

```sh
pip install '.[full]'
export SPAN_GATE_CACHE="$PWD/cache"
./fetch_kokoro.sh
span-gate --synth P022 --json
```

Use a virtual environment to keep these dependencies isolated. Source runs default to the checkout's `cache/` directory. The installed CLI defaults to `~/.cache/span-gate`; set `SPAN_GATE_CACHE` so the fetch script and CLI share a directory.

Frozen reproduction install for arm64 macOS:

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest==9.2.0
./fetch_kokoro.sh                      # Kokoro files into cache/tts, SHA-256 checked

.venv/bin/python -c "import gates; gates.selfcheck()"   # unit checks, no models (numpy + cryptography only)
.venv/bin/python -m pytest -q test_gates.py
```

Reduced run, 5 pairs, reusing the shipped thresholds (about 1 minute after downloads; AudioSeal and Whisper tiny weights download on first use into `cache/`):

```sh
.venv/bin/python pilot.py --pairs 5 --thresholds results/v4/thresholds.json
.venv/bin/python summarize.py
```

Full run, 100 calibration clips, 300 audit clips, 60 pairs (about 21 minutes in the original run):

```sh
.venv/bin/python pilot.py
.venv/bin/python summarize.py
```

Outputs go to `out/` and the scripts refuse to overwrite it; delete `out/` to rerun. To recheck the shipped numbers without any models: `.venv/bin/python summarize.py --dir results` (rewrites `results/summary.json`; `git diff` should show no change). Use the light dependencies for this check. For replay of a local pilot, pass `--replay-dir out`. Attack thresholds are stored in `out/attack-thresholds.json`.

Reduced runs report `"verdict": "REVISE"`. The GO/KILL rule applies to the full allocation. The original arms and historical replay retain their benchmark parser. The separate command-only controls use the live grammar.

## Layout

- `pilot.py` runs calibration, audit and pair evaluation; `runtime.py` holds model loading and CPU settings; `allocation.py` / `allocation.json` define every text, voice, speed and pair (seed 20261002); `summarize.py` computes the table and bootstrap intervals (5,000 resamples over pairs).
- `attack.py` runs the removal-attack arm and, with `--summarize DIR`, writes `DIR/attack-summary.json`.
- `results/` holds the historical run. `results/v4/` holds the command-span calibration, audit, pair evidence and codec/noise results.
- `docs/PROTOCOL.md` and `docs/NOVELTY.md` are the original preregistration and novelty text. They mention file names of the original project (`freeze.json`, `sources/`) that are not in this repo.

AudioSeal and Whisper load verified copies from private temporary directories. The shared download cache supplies the requested files, and adjacent cache configuration is excluded.

## Known caveat in the setup

espeak-ng, used by Kokoro for phonemes, crashed here when the venv sat under a very long path (194 characters; 159 worked). `runtime.py` uses a private copy under the model cache's `tmp/` directory for long paths and removes it on normal process exit.

## CI

GitHub Actions runs Ruff, byte compilation, ShellCheck and `pytest test_gates.py`. It re-derives the historical and v4 summaries, regenerates `allocation.json`, `results/attack-table.md` and `docs/figure.svg`, and checks them against the committed outputs. CI pins actions by commit and verifies dependency hashes using the lockfile and CI tooling requirements. The Linux smoke job runs on schedule, manual dispatch and pull requests that touch model execution. It installs the locked full dependencies on Python 3.12 and requires exactly one live P022 `MUSIC_STOP` action. Model-free tests exercise both admission and rejection with stubbed ASR and detector output. The v4 evidence was generated and smoke-tested on arm64 macOS.

## Citing

[CITATION.cff](CITATION.cff) has the metadata for this repository (GitHub shows it under "Cite this repository"). For the ideas themselves, cite the prior work listed above.

