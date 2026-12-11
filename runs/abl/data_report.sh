#!/bin/bash
# =============================================================================
# Data report from the manifests of the built sources (CPU, seconds). Run from the repo root, with NANOCHAT_BASE_DIR set.
#
#   bash runs/abl/data_report.sh                                   # all built pretraining sources
#   bash runs/abl/data_report.sh configs/mixtures/final_web_heavy.json 3.55e9
#                                                                 # + will this mixture repeat data at 3.55B tokens?
#
# Prints per source: documents kept, removed by decontamination / duplicates, characters, ~tokens (chars / 4.3)
# and the fingerprint. With a mixture and a token count it compares what the mixture needs with what exists.
# "needs" = weight x tokens / CROP (CROP = 0.65: best-fit packing crops about 35% of the document tokens; code and
# math pages may crop more, so keep a margin). Its output is also the source for the decontamination table of the report.
# =============================================================================
set -e
source .venv/bin/activate 2>/dev/null || true
python - "$@" <<'EOF'
import json, os, sys
from nanochat.common import get_base_dir
from nanochat.dataset import load_mixture
CHARS_PER_TOKEN, CROP = 4.3, 0.65
data = os.path.join(get_base_dir(), "data")
rows = {}
for name in sorted(os.listdir(data)):
    p = os.path.join(data, name, "manifest.json")
    if not os.path.exists(p):
        continue
    m = json.load(open(p))
    if m["kind"] != "pretrain":
        continue
    c = m["counts"]
    rows[name] = dict(tokens=m["train_chars"] / CHARS_PER_TOKEN, fp=m["fingerprint"][:12])
    print(f"{name:14s} raw {c['raw']:>9,} train {c['train']:>9,} val {c['val']:>5,} duplicates {c['duplicates']:>8,} "
          f"contaminated {c['contaminated']:>4,} filtered {c['filtered']:>8,} | ~{rows[name]['tokens']/1e9:5.2f}B tokens | {rows[name]['fp']}")
if len(sys.argv) > 2:
    mix, total = load_mixture(sys.argv[1]), float(sys.argv[2])
    print(f"\nmixture {sys.argv[1]} at {total/1e9:.2f}B training tokens (crop factor {CROP}):")
    for name, w in mix:
        need = w * total / CROP
        have = rows.get(name, {}).get("tokens", 0)
        flag = "OK" if have >= need * 1.1 else ("TIGHT" if have >= need else "REPEATS")
        print(f"  {name:14s} weight {w:.2f} needs ~{need/1e9:5.2f}B, has ~{have/1e9:5.2f}B -> {flag}")
EOF
