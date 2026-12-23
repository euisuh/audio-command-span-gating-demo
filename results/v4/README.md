# Command-span calibration and validation

Version 4 calibrates the live gate's localization cutoff using the lowest command-word score for each of 100 unmarked command-only clips. Each word score is the lower of its padded and unpadded 10th percentiles. Missing commands or invalid timing contribute zero. Admission requires a score strictly above the 99th sorted calibration value and a matching command-span decode.

The audit uses 300 command-only clips with voices held out from calibration. The paired controls cover marked command segments, complete unmarked commands and unmarked command words following a marked polite prefix. The unmarked controls cross four commands, three voices and five speeds. The codec and noise run uses the same controls and the exact calibrated threshold file.

Recheck the raw evidence with the light install.

```sh
python summarize.py --dir results/v4
python attack.py --summarize results/v4
span-gate --replay P022 --replay-dir results/v4 --condition command-benign --json
```

Regenerate the experiment in a clean checkout with the full install, the pinned model assets and FFmpeg.

```sh
python pilot.py
python attack.py --thresholds out/thresholds.json
python summarize.py --dir out
python attack.py --summarize out
```

The bundled run used CPU inference on arm64 macOS with Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Torch 2.14.1, AudioSeal 0.2.0, faster-whisper 1.2.1, CTranslate2 4.8.2, Kokoro ONNX 0.4.7, ONNX Runtime 1.30.0 and FFmpeg 9.0.2. Recorded audio and probability paths refer to the run's local cache. The JSONL evidence contains scores and decodes for model-free verification.
