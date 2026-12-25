'''
Download a BigBIO query set (bc5cdr, ask_a_patient): every split, to <data_root>/QA/<name>/splits/<split>.parquet.
Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B -m data.load_datasets <name>
'''
import sys
from pathlib import Path

from datasets import load_dataset
from omegaconf import OmegaConf

if __name__ == "__main__":
    name = sys.argv[1]
    # trust_remote_code runs the loader script from the bigbio/<name> repo
    data = load_dataset(f"bigbio/{name}", name=f"{name}_bigbio_kb", trust_remote_code=True)
    print(data)
    out = Path(OmegaConf.load("configs/train.yaml").data_root) / "QA" / name / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        rows.to_parquet(out / f"{split}.parquet")
