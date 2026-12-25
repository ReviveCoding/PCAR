"""Replay a single PCAR v0.1b experiment in a new directory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import verify
from pcar_common.experiment import worker_env

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("experiment", choices=["lm", "fused", "extract", "qwen"])
parser.add_argument("target", type=Path)
parser.add_argument(
    "--inputs", type=Path, default=Path(os.environ.get("PCAR_INPUTS", root.parent / "inputs"))
)
parser.add_argument("--model", type=Path, help="Qwen2.5-7B-Instruct local snapshot")
parser.add_argument(
    "--primary-only",
    action="store_true",
    help="Run all original seeds for c4/pair only in lm or fused.",
)
a = parser.parse_args()
if a.primary_only and a.experiment not in ("lm", "fused"):
    parser.error("--primary-only is available for lm and fused")
dest = a.target.resolve()
cache = a.inputs.resolve()
work = dest / "PCAR_v0.1b"
train = dest / "inputs"
verify.evidence()
meta = verify.META
lm = a.experiment in ("lm", "fused")
if not lm:
    if not a.model or not (a.model / "model.safetensors.index.json").is_file():
        parser.error("Supply a local Qwen2.5-7B-Instruct snapshot using --model.")
    model = str(a.model.resolve())
    verify.model(a.model)
dest.mkdir(parents=True, exist_ok=False)
work.mkdir()
train.mkdir()

env = worker_env(dest, CUDA_CACHE_DISABLE='1', TEMP=str(work), TMP=str(work))


def run(*command, directory=work):
    subprocess.run([sys.executable, "-B", "-u", *command], check=True, cwd=directory, env=env)


for file in (root / ("gpu" if lm else "large")).iterdir():
    if file.suffix in (".py", ".cu") or file.name in (
        "mainplan.json",
        "fuseplan.json",
        "plan715.json",
    ):
        shutil.copyfile(file, work / file.name)

if lm:
    for book in meta["books"]:
        name = f"book{book}.bin"
        if (cache / name).is_file():
            shutil.copyfile(cache / name, train / name)
        else:
            run(
                "-c",
                """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from books import data
data(int(sys.argv[1]))
""",
                book,
            )
            (work / name).replace(train / name)
    verify.books(train)
    if a.primary_only:
        plan = work / ("mainplan.json" if a.experiment == "lm" else "fuseplan.json")
        data = json.loads(plan.read_bytes())
        data["arms"] = ["c4/pair"]
        plan.write_text(json.dumps(data), encoding="utf-8")
    if a.experiment == "lm":
        run("trial15.py", "main15.jsonl", "mainplan.json")
    else:
        run("kernel_check.py")
        run("fuse_train.py", "fuse15.jsonl", "fuseplan.json")
else:
    for name in ("extract.py", "corpus.py"):
        shutil.copyfile(work / name, train / name)
    if (cache / "tokens12.tmp").is_file():
        shutil.copyfile(cache / "tokens12.tmp", train / "tokens12.tmp")
    else:
        run(
            "-c",
            """import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from corpus import build
from tokenizers import Tokenizer
rows = build(Tokenizer.from_file(str(Path(sys.argv[1]) / 'tokenizer.json')))
assert rows[1]['input'] == sys.argv[2]
with open('tokens12.tmp','x') as g:
    json.dump(rows,g)
""",
            model,
            meta["rows"]["tokens12.tmp"],
            directory=train,
        )
    if (cache / "pairs15.tmp").is_file():
        shutil.copyfile(cache / "pairs15.tmp", work / "pairs15.tmp")
    else:
        for folder, script in (("dedup_a", "fresh.py"), ("dedup_b", "paired14.py")):
            stage = dest / folder
            stage.mkdir()
            shutil.copyfile(train / "corpus.py", stage / "corpus.py")
            shutil.copyfile(root / "inputs" / script, stage / script)
            run(script, model, directory=stage)
        run("paired15.py", model)
    verify.tokens(train, work)
    run("extract.py", model, "extract12.jsonl", directory=train)
    run("extract.py", model, "extract15.jsonl")
    if a.experiment == "qwen":
        run("clock15.py", model, "clock15.jsonl")
print("Outputs in", dest)
