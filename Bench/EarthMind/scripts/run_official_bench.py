"""
Usage: python run_official_bench.py <args of bench_earthmind.py>
The LMDB and parquet paths are read from Bench/config.yaml, unless --lmdb-file / --metadata-file are given.
The script hard-codes types=["mcq", "binary"]; env BENTXT_TYPES (e.g. "captioning") overrides only that
argument and env BENTXT_SHARD="i/n" keeps every n-th sample (one process per GPU); everything else (prompt incl. the
captioning area prefix, image scaling, decoding) is unchanged."""
import os
import runpy
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent  # Bench/EarthMind/scripts
OFFICIAL = HERE.parent                  # Bench/EarthMind  (bench_earthmind.py)
BENCH = OFFICIAL.parent                 # Bench            (ben_txt_datamodule.py, config.yaml)
for p in (BENCH, OFFICIAL, HERE):       # HERE ends up first
    sys.path.insert(0, str(p))

# Pass the paths from config.yaml on to bench_earthmind.py as command line arguments
CONFIG = BENCH / "config.yaml"
with open(CONFIG) as f:
    paths = yaml.safe_load(f)["paths"]
for flag, key in (("--lmdb-file", "lmdb_path"), ("--metadata-file", "metadata_path")):
    if any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:]):
        continue
    if not os.path.exists(paths[key]):
        sys.exit(f"{key} from {CONFIG} does not exist: {paths[key]}")
    sys.argv += [flag, str(paths[key])]
    print(f"{flag} {paths[key]}", flush=True)

types_env = os.environ.get("BENTXT_TYPES")
shard_env = os.environ.get("BENTXT_SHARD")  # "i/n": keep rows i, i+n, ... (merge with merge_official.py)
ids_env = os.environ.get("BENTXT_IDS")  # "id1,id2": keep only these annotation IDs (spot checks)

from ben_txt_datamodule import BENTxTDataset  # noqa: E402

_orig_init = BENTxTDataset.__init__


def _init(self, *a, **kw):
    if types_env:
        kw["types"] = types_env.split(",")
    _orig_init(self, *a, **kw)
    if ids_env:
        keep = {int(x) for x in ids_env.split(",")}
        self.text_data = self.text_data[self.text_data["ID"].isin(keep)].reset_index(drop=True)
    if shard_env:
        i, n = map(int, shard_env.split("/"))
        self.text_data = self.text_data.iloc[i::n].reset_index(drop=True)


BENTxTDataset.__init__ = _init

sys.argv[0] = str(OFFICIAL / "bench_earthmind.py")
runpy.run_path(sys.argv[0], run_name="__main__")