"""Shared CPU runtime. Model cache and outputs are independent of the installed package."""
import os
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / "cache" if (ROOT / "fetch_kokoro.sh").is_file() else Path.home() / ".cache/span-gate"
CACHE = Path(os.environ.get("SPAN_GATE_CACHE", DEFAULT_CACHE)).resolve()

import atexit
import shutil
import tempfile
import json
import numpy as np
from .gates import MESSAGE
from .model_weights import AUDIOSEAL_REVISION, WHISPER_REVISION, sha, verified_weight


def configure():
    """Supply cache defaults before a model loader imports its dependencies."""
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    for name, value in {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "HF_HOME": str(CACHE / "hf"),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "AUDIOSEAL_CACHE_DIR": str(CACHE),
        "XDG_CACHE_HOME": str(CACHE),
        "TORCH_HOME": str(CACHE / "torch"),
        "TMPDIR": str(CACHE / "tmp"),
    }.items():
        os.environ.setdefault(name, value)


def espeak_config():
    """espeak-ng fails (prints a bogus phontab error and the process dies) when the espeakng_loader
    package sits under a very long path, as in a deeply nested venv. Observed here with a 194
    character data path; a 159 character one worked. If the path is long, run from a short copy."""
    import espeakng_loader
    from kokoro_onnx.config import EspeakConfig

    data, lib = espeakng_loader.get_data_path(), espeakng_loader.get_library_path()
    if len(data) < 150:
        return EspeakConfig(data_path=data, lib_path=lib)
    short = Path(tempfile.mkdtemp(dir=CACHE / "tmp", prefix="espeakng_")) / "loader"
    atexit.register(shutil.rmtree, short.parent, ignore_errors=True)
    shutil.copytree(Path(lib).parent, short)
    return EspeakConfig(data_path=str(short / "espeak-ng-data"), lib_path=str(short / Path(lib).name))


def tts_model():
    configure()
    assets = {
        "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
        "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    }
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp", prefix="verified-") as private:
        folder = Path(private)
        for name, digest in assets.items():
            path = CACHE / "tts" / name
            try:
                shutil.copyfile(path, folder / name)
            except FileNotFoundError as exc:
                raise RuntimeError(f"{path} missing; run fetch_kokoro.sh with SPAN_GATE_CACHE={CACHE}") from exc
            if sha(folder / name) != digest:
                raise RuntimeError(f"SHA-256 mismatch for {path}")
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(folder / "kokoro-v1.0.onnx"),
                                       sess_options=options, providers=["CPUExecutionProvider"])
        return Kokoro.from_session(session, str(folder / "voices-v1.0.bin"),
                                   espeak_config=espeak_config())


def synth(tts, text, voice, speed=1.0):
    from scipy.signal import resample_poly

    audio, sr = tts.create(text, voice=voice, speed=speed,
                           lang="en-gb" if voice.startswith("b") else "en-us")
    if not (sr == 24000 and len(audio) and np.max(np.abs(audio)) > 0.01):
        raise RuntimeError("TTS output failed sanity check")
    audio = resample_poly(audio, 2, 3).astype(np.float32)
    return np.pad(audio, (640, 640))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def models():
    configure()
    import torch
    from audioseal import AudioSeal

    torch.set_num_threads(2)
    torch.manual_seed(20261002)
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp", prefix="verified-") as private:
        generator_path = verified_weight("facebook/audioseal", AUDIOSEAL_REVISION, "generator_base.pth",
                                         "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748",
                                         directory=Path(private))
        generator = AudioSeal.load_generator(str(generator_path), nbits=len(MESSAGE), device="cpu").eval()
    return generator, *inference_models()


@lru_cache(maxsize=1)
def inference_models():
    configure()
    from audioseal import AudioSeal
    from faster_whisper import WhisperModel

    whisper_files = {
        "model.bin": "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1",
        "config.json": "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8",
        "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
        "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    }
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp", prefix="verified-") as private:
        folder = Path(private)
        detector_path = verified_weight("facebook/audioseal", AUDIOSEAL_REVISION, "detector_base.pth",
                                        "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9",
                                        directory=folder)
        detector = AudioSeal.load_detector(str(detector_path), nbits=len(MESSAGE), device="cpu").eval()
        detector_path.unlink()
        for name, digest in whisper_files.items():
            verified_weight("Systran/faster-whisper-tiny", WHISPER_REVISION, name, digest, directory=folder)
        asr = WhisperModel(str(folder), device="cpu", compute_type="int8",
                           cpu_threads=2, num_workers=1, local_files_only=True)
    return detector, asr


def mark(generator, audio, message=None):
    import torch

    wav = torch.from_numpy(audio.copy())[None, None]
    with torch.inference_mode():
        residual = generator.get_watermark(wav, message=torch.tensor([MESSAGE if message is None else message]))
    return (wav + residual)[0, 0].numpy().copy()


def detect(detector, audio):
    import torch

    with torch.inference_mode():
        probability, bits = detector(torch.from_numpy(audio.copy())[None, None])
    p = probability[0, 1].numpy().copy()
    return p, (bits[0].numpy() >= 0.5).astype(int).tolist()


def transcribe(asr, audio):
    segments, _ = asr.transcribe(audio, language="en", beam_size=1, temperature=0,
                                word_timestamps=True, vad_filter=False,
                                condition_on_previous_text=False)
    return [{"word": w.word, "start": w.start, "end": w.end}
            for segment in segments for w in segment.words]
