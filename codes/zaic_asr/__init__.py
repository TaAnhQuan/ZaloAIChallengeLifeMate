"""zaic_asr: the ASR library for ZAC 2026 (vinai/PhoWhisper-medium). Audio paths in, text out.

    from codes.zaic_asr import ASR
    asr = ASR(offline=True)                            # the model loads on the first call
    asr.transcribe_many(paths, batch_size=8)           # -> list of transcripts, same order

Transcript export, WER and data-exploration helpers live in `codes.asr_tools`, not here.
"""
from importlib import import_module

_EXPORTS = {
    "ASR": ".model",
    "transcribe": ".model",
    "load_audio": ".audio",
    "audio_fingerprint": ".fingerprint",
    "configure_determinism": ".runtime",
    "MODEL_ID": ".config",
    "REVISION": ".config",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
