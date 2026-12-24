"""Audio command-span gating."""
from importlib.resources import files

SOURCE = files(__name__).parent


def resource(name):
    packaged = files(__name__).joinpath(name)
    return packaged if packaged.is_file() else SOURCE.joinpath(name)


from .gates import evaluate as evaluate
from .cli import gate_action as gate_action, infer_clip as infer_clip, main as main, read_audio as read_audio
