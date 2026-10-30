"""zaic_asr: speech recognition for ZAC 2026 with vinai/PhoWhisper-small.

    from zaic_asr import ASR
    asr = ASR()                                        # the model loads on the first call
    asr.transcribe("data/train/audio/x.wav")           # -> transcript
    asr.transcribe_many(paths, batch_size=8)           # -> list of transcripts, same order
"""
from .audio import load_audio  # noqa: F401
from .dataset import audio_items, transcribe_records  # noqa: F401
from .metrics import evaluate, normalize, wer  # noqa: F401
from .model import ASR, MODEL_ID, transcribe  # noqa: F401
