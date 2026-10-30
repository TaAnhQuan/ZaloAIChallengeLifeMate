"""python -m zaic_asr a.wav b.wav [--device cuda:0] [--batch-size 8] [--cache asr_cache.jsonl] [--json]"""
import argparse
import json

from .model import MODEL_ID, ASR


def main():
    ap = argparse.ArgumentParser(prog="zaic_asr", description="Transcribe WAV files with PhoWhisper.")
    ap.add_argument("audio", nargs="+", help="paths of WAV files")
    ap.add_argument("--model", default=MODEL_ID, help="Hugging Face model id or local folder")
    ap.add_argument("--device", default=None, help="cuda:0, cpu, ... (default: cuda if available)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cache", default=None, help="JSONL file that stores finished transcripts")
    ap.add_argument("--json", action="store_true", help="print one JSON object per file")
    a = ap.parse_args()

    asr = ASR(a.model, device=a.device, cache=a.cache)
    for path, text in zip(a.audio, asr.transcribe_many(a.audio, batch_size=a.batch_size)):
        print(json.dumps({"path": path, "text": text}, ensure_ascii=False) if a.json else f"{path}\t{text}")


if __name__ == "__main__":
    main()
