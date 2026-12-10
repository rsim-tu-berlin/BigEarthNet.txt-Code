"""Merge sharded outputs of the official bench script: python merge_official.py OUT.json SHARD.json [...]"""
import json
import sys

out, parts = sys.argv[1], sys.argv[2:]
model, rows = None, []
for p in parts:
    with open(p) as f:
        d = json.load(f)
    model = model or d["model"]
    rows += d["results"]
rows.sort(key=lambda r: r["ID"])
assert len({r["ID"] for r in rows}) == len(rows), "duplicate IDs"
with open(out, "w") as f:
    json.dump({"model": model, "results": rows}, f, indent=2, ensure_ascii=False)
print(out, len(rows), {t: sum(r["type"] == t for r in rows) for t in sorted({r["type"] for r in rows})})
