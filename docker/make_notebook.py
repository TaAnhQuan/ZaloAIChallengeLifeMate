"""Regenerate docker/predict_notebook.ipynb (DRAFT timing notebook required by the organizer guide)."""
import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


CELLS = [
    md("# LifeMate timing notebook (DRAFT)\n\nRun all cells. Writes /result/jupyter_submission.jsonl: the same rows as "
       "submission.jsonl, including the per-sample time in ms."),
    code("# Step 1: fixed seed\nimport sys\nsys.path.insert(0, \"/code\")\nimport predict as P\nP.seed_everything(42)"),
    code("# Step 2: load the models and resources (offline, from the image)\n"
         "asr, backend, load_seconds = P.load_everything()\nprint(\"model load seconds:\", round(load_seconds, 1))"),
    code("# Step 3: read the test cases from the mounted split\nimport json\n"
         "SPLIT = P.detect_split()\n"
         "with open(P.DATA / SPLIT / f\"{SPLIT}.jsonl\", encoding=\"utf-8\") as f:\n    test_cases = [json.loads(line) for line in f]\n"
         "from zaic_tools import ToolEnv  # the split's own tool package (one ToolEnv per sample is created inside predict)\n"
         "print(SPLIT, len(test_cases), \"test cases\")"),
    code("# Step 4: predict (ASR -> LLM -> env.call per sample) and record the time of every sample in ms\n"
         "from codes.agent.docker_predict import predict\n"
         "from codes.agent.release_config import load_agent_settings\n"
         "settings = load_agent_settings(P.AGENT_CONFIG, P.CODE)  # same settings as predict.sh\n"
         "summary = predict(P.DATA, SPLIT, \"/result/jupyter_submission.jsonl\", asr=asr, backend=backend,\n"
         "                  settings=settings)\nasr.close()\nprint(summary)"),
]

if __name__ == "__main__":
    notebook = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    target = Path(__file__).with_name("predict_notebook.ipynb")
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {target} with {len(CELLS)} cells")
