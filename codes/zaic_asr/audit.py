"""WER and a heuristic review queue; no model or third-party imports."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re

from .metrics import _edits, normalize, wer


CUES = {
    "amounts": re.compile(r"\b(?:nghìn|ngàn|triệu|tỷ)\b|\b(?:\d[\d.,]*|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười|mươi|trăm)\s+đồng\b", re.I),
    "times": re.compile(r"\b(?:giờ|phút|rưỡi|kém|sáng|chiều|tối|mai|mốt|ngày|tháng|tuần)\b", re.I),
    "negation": re.compile(r"\b(?:không|đừng|chưa|khỏi|hủy|huỷ|thôi)\b", re.I),
    "corrections": re.compile(r"\b(?:à không|ấy nhầm|nhầm|lộn|khoan)\b", re.I),
}
COMMON_CAPITALS = set("anh chị em tôi mình con cô chú bác bố mẹ dạ vâng ừ ờ nè này ê ôi ui trợ lý nhắc đặt bật tắt gọi chuyển gửi cho thêm mở hôm ngày sáng chiều tối mai giúp làm tìm xem nghe đây được thế vậy còn nếu lúc tên".split())


def risk_cues(reference: str) -> dict[str, list[str]]:
    """These are review candidates, not verified entity or semantic errors."""
    flags = {name: sorted({normalize(m.group()) for m in pattern.finditer(reference)})
             for name, pattern in CUES.items()}
    names = set()
    for match in re.finditer(r"\b[^\W_]+", reference):
        word = match.group()
        # Sentence-initial capitalization alone is not evidence of a name.
        if (len(word) > 1 and word[0].isupper() and word.lower() not in COMMON_CAPITALS
                and (match.start() > 0 or word.isupper())):
            names.add(word.lower())
    flags["names"] = sorted(names)
    return {name: words for name, words in flags.items() if words}


def audit_rows(rows: list[dict]) -> tuple[dict, list[dict]]:
    total_edits = total_words = 0
    scored = []
    groups = {name: Counter(clips=0, edits=0, reference_words=0, missing_cue_candidates=0)
              for name in ["names", *CUES]}
    for row in rows:
        ref_words, hyp_words = normalize(row["ref"]).split(), normalize(row["text"]).split()
        edits = _edits(ref_words, hyp_words)
        total_edits += edits
        total_words += len(ref_words)
        flags = risk_cues(row["ref"])
        missing = [f"{name}: {cue}" for name, cues in flags.items() for cue in cues
                   if not set(cue.split()) <= set(hyp_words)]
        sample = {**row, "wer": wer(row["ref"], row["text"]),
                  "risk_categories": sorted(flags), "missing_cues": missing}
        scored.append(sample)
        for name in flags:
            group = groups[name]
            group.update(clips=1, edits=edits, reference_words=len(ref_words),
                         missing_cue_candidates=int(any(m.startswith(name + ":") for m in missing)))
    return {
        "n_scored": len(scored), "word_edits": total_edits, "reference_words": total_words,
        "corpus_wer": total_edits / total_words if total_words else None,
        "mean_sample_wer": sum(r["wer"] for r in scored) / len(scored) if scored else None,
        "n_exact_normalized": sum(normalize(r["ref"]) == normalize(r["text"]) for r in scored),
        "risk_groups": {name: {**counts, "corpus_wer": counts["edits"] / counts["reference_words"] if counts["reference_words"] else None}
                        for name, counts in sorted(groups.items())},
        "risk_note": "Heuristic review candidates only; digit/spoken-number differences count as WER errors. No semantic accuracy is inferred.",
    }, scored


def review_candidates(scored: list[dict], limit: int) -> list[dict]:
    """Include examples of each risk group, then fill with the highest WER."""
    ranked = sorted(scored, key=lambda r: (-r["wer"], -len(r["missing_cues"]), r["id"], r["kind"]))
    selected = {}
    for category in ["names", "amounts", "times", "negation", "corrections"]:
        for row in [r for r in ranked if category in r["risk_categories"]][:min(4, limit)]:
            if len(selected) < limit:
                selected[(row["id"], row["kind"])] = row
    for row in ranked:
        if len(selected) == limit:
            break
        selected[(row["id"], row["kind"])] = row
    return list(selected.values())


def write_audit(report_dir: Path, rows: list[dict], coverage: dict, *, review_size: int = 40) -> dict:
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics, scored = audit_rows(rows)
    summary = {**coverage, **metrics}
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (report_dir / "per_clip.jsonl").open("w", encoding="utf-8") as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    fields = ["id", "kind", "path", "ref", "text", "wer", "risk_categories", "missing_cues", "verdict", "notes"]
    with (report_dir / "review_queue.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in review_candidates(scored, review_size):
            item = {k: row[k] for k in fields if k in row}
            item["risk_categories"] = ", ".join(row["risk_categories"])
            item["missing_cues"] = "; ".join(row["missing_cues"])
            writer.writerow(item)
    value = metrics["corpus_wer"]
    readable_wer = f"{value:.2%}" if value is not None else "not measured"
    lines = ["# Training-history ASR report", "", f"Mode: {coverage['mode']}. Status: {coverage['status']}.",
             f"Transcribed: {coverage['n_transcribed']}/{coverage['n_selected']} selected clips "
             f"({coverage['n_history_total']} total training-history clips).",
             f"Empty transcripts: {coverage['n_empty']}. Corpus WER: {readable_wer}.", "",
             "WER uses lowercase NFC text, punctuation removal, and whitespace tokens. "
             "Digits and spoken numbers are not equated.", "",
             "The review queue includes names, amounts, times, negation, and corrections when present. "
             "Capitalized-word and missing-cue flags are heuristics; they need manual review. "
             "These reports do not establish semantic slot accuracy.", "",
             "Inspect review_queue.csv against the reference and audio; fill verdict and notes. "
             "Do not edit the raw transcripts to improve the reported ASR score."]
    (report_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
