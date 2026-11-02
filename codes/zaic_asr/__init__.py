"""zaic_asr: speech recognition for ZAC 2026 with vinai/PhoWhisper-small.

    from codes.zaic_asr import ASR
    asr = ASR()                                        # the model loads on the first call
    asr.transcribe("data/train/audio/x.wav")           # -> transcript
    asr.transcribe_many(paths, batch_size=8)           # -> list of transcripts, same order
"""
from importlib import import_module

_EXPORTS = {
    "load_audio": ".audio",
    "audio_items": ".dataset",
    "transcribe_records": ".dataset",
    "evaluate": ".metrics",
    "normalize": ".metrics",
    "wer": ".metrics",
    "ASR": ".model",
    "MODEL_ID": ".config",
    "transcribe": ".model",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
