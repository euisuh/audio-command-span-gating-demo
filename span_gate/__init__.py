"""Audio command-span gating."""
from importlib.resources import files

from .cli import evaluate as evaluate, infer_clip as infer_clip, main as main, read_audio as read_audio

SOURCE = files(__name__).parent


def resource(name):
    packaged = files(__name__).joinpath(name)
    return packaged if packaged.is_file() else SOURCE.joinpath(name)
