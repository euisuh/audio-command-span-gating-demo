"""Pinned upstream checkpoints. Verify cached bytes before handing paths to model loaders."""
import hashlib
import shutil
from pathlib import Path


AUDIOSEAL_REVISION = "42c7567194f0975fe137ba499f5b973fc69b96f3"
WHISPER_REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_weight(repo, revision, filename, expected, *, directory=None):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, filename, revision=revision, token=False))
    if directory is not None:
        path = Path(shutil.copyfile(path, directory / filename))
    if sha(path) != expected:
        raise RuntimeError(f"SHA-256 mismatch for {repo}/{filename}: {path}")
    return path
