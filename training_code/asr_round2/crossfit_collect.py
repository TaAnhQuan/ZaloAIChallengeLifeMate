"""Collect the cross-fit hypotheses of the 3 fold models into one transcript file and one scored report.

Every training clip is transcribed by a model that never saw its sample or its audio. Output (in --crossfit-dir):
  crossfit_transcripts.jsonl   clip id, sample id, kind, turn_index, fold, hypothesis, model manifest sha256 (NO gold text)
  crossfit_hyp_scored.jsonl    the same clips with the gold text, for scoring only
and the report `reports/asr/round2/crossfit_wer.md` (raw/normalized WER, CER, critical tokens, slots, bootstrap intervals).
  python -m training_code.asr_round2.crossfit_collect
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import R1_DATA, R2, REPORTS, clip_key, load_gold_records, read_hyp, read_json, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402
from training_code.asr_round2.score_hyp import bootstrap_ci, score_rows, to_markdown  # noqa: E402


def collect(crossfit_dir: Path, train_manifest: Path, report: Path) -> dict:
    folds = read_json(crossfit_dir / "folds.json")
    expected = {clip_key(r): r for r in read_jsonl(train_manifest)}
    transcripts, scored = [], []
    for k in range(folds["folds"]):
        hyp = {clip_key(r): r for r in read_hyp(crossfit_dir / f"hyp_fold{k}.jsonl")}
        held = [r for r in read_jsonl(crossfit_dir / f"fold{k}_heldout.jsonl")]
        missing = [clip_key(r) for r in held if clip_key(r) not in hyp]
        if missing:
            raise SystemExit(f"fold {k}: {len(missing)} clips were not decoded, e.g. {missing[0]}")
        manifest_sha = sha256_file(crossfit_dir / f"model_fold{k}" / "merged" / "model_manifest.json")
        for r in held:
            h = hyp[clip_key(r)]
            if h["ref"] != r["text"]:
                raise SystemExit("hypothesis file does not belong to this fold manifest")
            transcripts.append({"clip_id": f"{r['id']}:{r['kind']}:{r.get('turn_index')}", "id": r["id"], "kind": r["kind"],
                                "turn_index": r.get("turn_index"), "fold": k, "hypothesis": h["hyp"], "model_manifest_sha256": manifest_sha})
            scored.append({"id": r["id"], "kind": r["kind"], "turn_index": r.get("turn_index"), "ref": r["text"], "hyp": h["hyp"], "fold": k})
    if {clip_key(t) for t in scored} != set(expected) or len(scored) != len(expected):
        raise SystemExit("the folds do not cover the training clips exactly once")
    write_jsonl(crossfit_dir / "crossfit_transcripts.jsonl", transcripts)
    write_jsonl(crossfit_dir / "crossfit_hyp_scored.jsonl", scored)
    score = score_rows(scored, load_gold_records())
    score["bootstrap"] = bootstrap_ci(score["per_sample"])
    score["name"] = "crossfit (3 fold models, each decoding clips it never saw)"
    write_json(crossfit_dir / "crossfit_score.json", score)
    per_fold = {}
    for k in range(folds["folds"]):
        part = score_rows([s for s in scored if s["fold"] == k], load_gold_records())
        per_fold[k] = part["sets"]["all"]
    text = to_markdown(score["name"], score)
    text += "\n## Per fold (all clips)\n\n| Fold | Clips | Raw WER | Normalized WER | Critical-token error |\n|---|---:|---:|---:|---:|\n"
    for k, a in per_fold.items():
        text += f"| {k} | {a['clips']} | {100 * a['raw_wer']:.2f}% | {100 * a['norm_wer']:.2f}% | {100 * a['crit_err']:.2f}% |\n"
    text += ("\nEach fold model was trained on two thirds of the 1,210 training samples with the run-1 recipe (3 fixed epochs), so these "
             "errors are somewhat higher than the full-data model would make on the same clips.\n")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    return score["sets"]["all"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossfit-dir", type=Path, default=R2 / "crossfit")
    parser.add_argument("--train-manifest", type=Path, default=R1_DATA / "train.jsonl")
    parser.add_argument("--report", type=Path, default=REPORTS / "round2" / "crossfit_wer.md")
    args = parser.parse_args(argv)
    a = collect(args.crossfit_dir, args.train_manifest, args.report)
    print(f"cross-fit: {a['clips']} clips, raw WER {100 * a['raw_wer']:.2f}%, normalized {100 * a['norm_wer']:.2f}%; wrote {args.report}")


if __name__ == "__main__":
    main()
