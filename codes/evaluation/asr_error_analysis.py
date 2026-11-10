"""Train-only diagnostic (not inference): relate ASR errors on the validation cases to the agent per-case score.

Reads gold text (audio_text) only for this analysis, never for inference. Does not open state files.
"""
import difflib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from codes.asr_tools.metrics import _edits, normalize  # noqa: E402

DIGIT = {"không": 0, "linh": 0, "lẻ": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5,
         "lăm": 5, "nhăm": 5, "sáu": 6, "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9}
BIG = {"nghìn": 1_000, "ngàn": 1_000, "triệu": 1_000_000, "tỷ": 1_000_000_000, "tỉ": 1_000_000_000}
NUMW = set(DIGIT) | {"mười", "mươi", "trăm"} | set(BIG)
NEG = {"không", "chưa", "đừng", "chẳng", "hủy", "huỷ"}


def parse_run(tokens):
    """Vietnamese number words -> int (best effort)."""
    total, group, i = 0, 0, 0
    cur = None  # pending digit
    for t in tokens:
        if t in DIGIT and t not in ("linh", "lẻ"):
            cur = DIGIT[t] if cur is None else cur * 10 + DIGIT[t]
        elif t in ("linh", "lẻ"):
            cur = None if cur is None else cur
        elif t == "trăm":
            group += (cur if cur is not None else 1) * 100
            cur = None
        elif t == "mười":
            group += 10 + 0
            cur = None
            group += 0
        elif t == "mươi":
            group += (cur if cur is not None else 1) * 10
            cur = None
        elif t in BIG:
            group += cur or 0
            total += (group or 1) * BIG[t]
            group, cur = 0, None
    group += cur or 0
    return total + group


def numberize(tokens):
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in NUMW and not (t == "năm" and i + 1 < len(tokens) and tokens[i + 1] in {"ngoái", "nay", "sau", "trước"}):
            j = i
            while j < len(tokens) and tokens[j] in NUMW:
                j += 1
            out.append(str(parse_run(tokens[i:j])))
            i = j
        else:
            out.append(t)
            i += 1
    return out


def prep(text):
    text = re.sub(r"(\d)\s*h\s*(\d*)", lambda m: f"{m.group(1)} giờ {m.group(2)}", text)
    text = text.replace("%", " phần trăm ")
    return text


def tokens_with_flags(text):
    """normalised tokens + parallel flag: original token looked like a proper noun (capital, not sentence start)."""
    toks, flags = [], []
    first = True
    for raw in prep(text).split():
        n = normalize(raw).split()
        for piece in n:
            toks.append(piece)
            flags.append((raw[:1].isupper() and not first))
        if n:
            first = False
    return toks, flags


def norm_tokens(text):
    return normalize(prep(text)).split()


def classify_edits(gold_toks, gold_flags, hyp_toks):
    c = Counter()
    sm = difflib.SequenceMatcher(a=gold_toks, b=hyp_toks, autojunk=False)
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            continue
        span = range(a0, a1)
        n = max(a1 - a0, b1 - b0)
        if any(re.search(r"\d", gold_toks[k]) for k in span) or any(re.search(r"\d", t) for t in hyp_toks[b0:b1]):
            c["number/time token"] += n
        elif any(gold_flags[k] for k in span):
            c["proper name"] += n
        elif any(gold_toks[k] in NEG for k in span):
            c["negation word"] += n
        else:
            c["other word"] += n
    return c


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recognition-run", type=Path, default=ROOT / "reports/validation-asr-v1")
    ap.add_argument("--score-dir", type=Path, default=ROOT / "reports/validation-agent-dev/report/score",
                    help="benchmark_report output's score/ folder (needs samples.jsonl)")
    ap.add_argument("--per-case-out", type=Path, default=ROOT / "reports/asr_error_per_case.json")
    args = ap.parse_args(argv)
    gold = {}
    for line in (ROOT / "data/train/train.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
    asr = {}
    for line in (args.recognition_run / "asr/recognized.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        asr[r["id"]] = r
    scores = {}
    for line in (args.score_dir / "samples.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        scores[r["id"]] = r

    raw_edits = raw_words = norm_edits = norm_words = 0
    cls = Counter()
    per_case = {}
    hist_loss = Counter()
    hist_clips = 0
    for sid, row in asr.items():
        rec = gold[sid]
        case = {"req_wer": None}
        for clip in row["clips"]:
            ref_text = rec["audio_text"] if clip["kind"] == "request" else rec["history"][clip["turn_index"]]["audio_text"]
            ref_raw, hyp_raw = normalize(ref_text).split(), normalize(clip["text"]).split()
            raw_edits += _edits(ref_raw, hyp_raw)
            raw_words += len(ref_raw)
            gt, gf = tokens_with_flags(ref_text)
            gt_n = numberize(gt)
            # keep flags aligned only approximately: numberize shortens number runs, flags there are False anyway
            gf_n = []
            gi = 0
            for tok in gt_n:
                gf_n.append(False)
            # recompute proper-name flags on non-number tokens by lookup
            name_set = {t for t, f in zip(gt, gf) if f and t not in NUMW}
            gf_n = [t in name_set for t in gt_n]
            ht_n = numberize(norm_tokens(clip["text"]))
            e = _edits(gt_n, ht_n)
            norm_edits += e
            norm_words += len(gt_n)
            c = classify_edits(gt_n, gf_n, ht_n)
            if clip["kind"] == "request":
                cls.update(c)
                nums_gold = [t for t in gt_n if re.fullmatch(r"\d+", t)]
                nums_ok = all(n in ht_n for n in nums_gold)
                names_ok = all(n in ht_n for n in name_set)
                case.update(req_wer=e / max(1, len(gt_n)), req_edits=e, nums=len(nums_gold), nums_ok=nums_ok,
                            names=len(name_set), names_ok=names_ok, exact=(gt_n == ht_n),
                            raw_wer=_edits(ref_raw, hyp_raw) / max(1, len(ref_raw)))
            else:
                hist_clips += 1
                hist_loss.update(c)
        per_case[sid] = case

    print("== Word error rate with and without number normalisation (all 651 clips)")
    print(f"raw WER (project metric):            {raw_edits}/{raw_words} = {raw_edits / raw_words:.2%}")
    print(f"WER after Vietnamese-number-to-digit: {norm_edits}/{norm_words} = {norm_edits / norm_words:.2%}")

    tot = sum(cls.values())
    print("\n== Edit classes in the 200 current-request clips (after number normalisation)")
    for k, v in cls.most_common():
        print(f"  {k:20s} {v:5d}  {v / tot:.1%}")

    print("\n== Agent score (Ollama 4B, fresh ASR) vs request-text quality")
    def agg(ids):
        ss = [scores[i]["sample_score"] for i in ids]
        sm = [scores[i]["state_match"] for i in ids]
        return len(ids), statistics.mean(ss) * 100, sum(sm) / len(sm) * 100
    ids = list(per_case)
    print("overall n=%d score=%.2f state_match=%.1f%%" % agg(ids))
    for label, f in [("normalised text exactly equals gold", lambda c: c["exact"]),
                     ("not exact", lambda c: not c["exact"])]:
        sel = [i for i in ids if f(per_case[i])]
        print(f"{label:40s} n=%d score=%.2f state_match=%.1f%%" % agg(sel))
    print("-- by gold outcome AND exactness")
    for outcome in ("no_call", "clarification", "single_call", "multi_call"):
        pass
    bins = [(0, 0.0001, "WER 0"), (0.0001, 0.15, "0<WER<=15%"), (0.15, 0.30, "15-30%"), (0.30, 0.50, "30-50%"), (0.5, 9, ">50%")]
    print("-- by request WER (normalised)")
    for lo, hi, name in bins:
        sel = [i for i in ids if lo < per_case[i]["req_wer"] <= hi or (lo == 0 and per_case[i]["req_wer"] == 0)]
        if lo == 0:
            sel = [i for i in ids if per_case[i]["req_wer"] == 0]
        if sel:
            print(name.ljust(14) + " n=%d score=%.2f state_match=%.1f%%" % agg(sel))
    print("-- numbers in the request")
    has_nums = [i for i in ids if per_case[i]["nums"] > 0]
    ok = [i for i in has_nums if per_case[i]["nums_ok"]]
    bad = [i for i in has_nums if not per_case[i]["nums_ok"]]
    none = [i for i in ids if per_case[i]["nums"] == 0]
    print("no number in request       n=%d score=%.2f state_match=%.1f%%" % agg(none))
    print("numbers all preserved      n=%d score=%.2f state_match=%.1f%%" % agg(ok))
    print("some number lost/changed   n=%d score=%.2f state_match=%.1f%%" % agg(bad))
    print("-- proper names in the request")
    has_n = [i for i in ids if per_case[i]["names"] > 0]
    nok = [i for i in has_n if per_case[i]["names_ok"]]
    nbad = [i for i in has_n if not per_case[i]["names_ok"]]
    nnone = [i for i in ids if per_case[i]["names"] == 0]
    print("no proper name             n=%d score=%.2f state_match=%.1f%%" % agg(nnone))
    print("names all preserved        n=%d score=%.2f state_match=%.1f%%" % agg(nok))
    print("some name lost/changed     n=%d score=%.2f state_match=%.1f%%" % agg(nbad))
    print("-- both numbers and names preserved vs any lost")
    allok = [i for i in ids if per_case[i]["nums_ok"] and per_case[i]["names_ok"]]
    anybad = [i for i in ids if not (per_case[i]["nums_ok"] and per_case[i]["names_ok"])]
    print("all numbers+names preserved n=%d score=%.2f state_match=%.1f%%" % agg(allok))
    print("anything lost               n=%d score=%.2f state_match=%.1f%%" % agg(anybad))
    print("\n== History clips: edit classes (%d clips)" % hist_clips)
    th = sum(hist_loss.values())
    for k, v in hist_loss.most_common():
        print(f"  {k:20s} {v:5d}  {v / th:.1%}")
    # examples
    print("\n== examples of lost numbers/names (request)")
    shown = 0
    for sid in ids:
        c = per_case[sid]
        if not (c["nums_ok"] and c["names_ok"]) and shown < 8:
            req = asr[sid]["clips"][0]["text"]
            print(f"{sid} score={scores[sid]['sample_score']:.2f}\n  GOLD: {gold[sid]['audio_text']}\n  ASR : {req}")
            shown += 1
    json.dump(per_case, open(args.per_case_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
