"""MVP v2 isolated outputs, public-source audit and Development-only evaluation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
from src.entity_matching.integrity import normalize_name, sha256_file
from src.entity_matching.storage import atomic_json

SEED = 567
OLD = ROOT / 'models/pharmamatcher/stage_mvp/PharmaMatcher_MVP'
OUT = ROOT / 'models/pharmamatcher/stage_mvp_v2/PharmaMatcher_MVP_v2'
REPORT = ROOT / 'reports/entity_matching/stage_mvp_v2'
E22 = ROOT / 'data/external/multilingual_e2_2_v1'
NORMAL = ROOT / 'data/external/multilingual_e2_1_v1/normalized'
REPORT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def td_rows(path):
    with Path(path).open('rb') as f:
        for line in f:
            if b'"split": "Train"' in line or b'"split": "Development"' in line:
                yield json.loads(line)


def write_csv(name, values):
    values = list(values)
    fields = list(dict.fromkeys(k for r in values for k in r))
    with (REPORT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(values)


def status(stage, text):
    (REPORT / f'status_{stage}.md').write_text('# ' + stage + ' — 02.12.2026\n\n' + text + '\n', encoding='utf-8')


def stable(namespace, value):
    return 'PME2-' + hashlib.sha256((namespace + ':' + value).encode()).hexdigest()[:24]


def data_guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0]))
        if p.name in {'siamese_test.csv', 'holdout_sealed.jsonl'} or 'sealed' in p.name.lower():
            raise RuntimeError('Closed Test/Holdout content must not be opened: ' + str(p))


sys.addaudithook(data_guard)
