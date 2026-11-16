#!/bin/bash
# Release check of the built image with the organizer's conditions (docs/asr_round2/docker_requirements.md): no network,
# /data read-only, fresh /result. Runs predict.sh, then the notebook headless ("run all"), and scores both outputs.
#
#   scripts/docker_release_check.sh <image> <data-folder> <ids-file> [environment-folder]
#
# <data-folder> holds <split>/ like the organizer mount. For a train-split subset, pass the organizer's
# data/train/train_environment as [environment-folder]: it is mounted read-only over <data-folder>/train/train_environment,
# so environment files are never copied. Output: <data-folder>/../result-<timestamp>/ (submission.jsonl,
# jupyter_submission.jsonl, logs, scores).
set -euo pipefail
IMAGE=${1:?image}; DATA=$(realpath "${2:?data folder}"); IDS=$(realpath "${3:?ids file}"); ENVS=${4:-}
cd "$(dirname "$0")/.."
OUT=$(dirname "$DATA")/result-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"; chmod 777 "$OUT"
MOUNTS=(-v "$DATA:/data:ro" -v "$OUT:/result")
[ -n "$ENVS" ] && MOUNTS+=(-v "$(realpath "$ENVS"):/data/train/train_environment:ro")
RUN=(docker run --rm --gpus '"device=0"' --network none "${MOUNTS[@]}" "$IMAGE")

echo "== predict.sh"; "${RUN[@]}" 2>&1 | grep --line-buffered -v "Loading weights" | tee "$OUT/predict.log"
echo "== notebook (run all)"
"${RUN[@]}" bash -c "cd /code && /opt/venv-agent/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output /result/predict_notebook.executed.ipynb predict_notebook.ipynb" 2>&1 | tee "$OUT/notebook.log"

for name in submission jupyter_submission; do   # the scorer takes leaderboard rows (no time field)
  python3 -c 'import json,sys; [print(json.dumps({k: r[k] for k in ("id", "tool_calls", "state_hash")}, ensure_ascii=False))
    for r in map(json.loads, open(sys.argv[1], encoding="utf-8")) ]' "$OUT/$name.jsonl" > "$OUT/$name.no_time.jsonl"
  python3 -B -m codes.evaluation.score --predictions "$OUT/$name.no_time.jsonl" --ids-file "$IDS" --output-dir "$OUT/score-$name" \
    > "$OUT/score-$name.log" 2>&1 || { echo "scoring $name failed:"; tail -5 "$OUT/score-$name.log"; }
done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for name in ("submission", "jupyter_submission"):
    rows = [json.loads(l) for l in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keys_ok = all(set(r) == {"id", "tool_calls", "state_hash", "time"} and isinstance(r["time"], int) for r in rows)
    times = [r["time"] for r in rows]
    score = json.loads((out / f"score-{name}/summary.json").read_text())["local_score_100"] if (out / f"score-{name}/summary.json").exists() else None
    print(f"{name}: {len(rows)} rows, fields ok {keys_ok}, max time {max(times)} ms, over 30 s {sum(t > 30000 for t in times)}, "
          f"local score {score}")
a = {json.loads(l)["id"]: json.loads(l)["state_hash"] for l in (out / "submission.jsonl").open(encoding="utf-8")}
b = {json.loads(l)["id"]: json.loads(l)["state_hash"] for l in (out / "jupyter_submission.jsonl").open(encoding="utf-8")}
print("state hashes equal in both outputs:", sum(a[k] == b.get(k) for k in a), "of", len(a))
PY
echo "Output: $OUT"
