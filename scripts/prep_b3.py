"""生成 B3 组成保持打乱序列（独立于 experiment.py，确保 experiment.py 零提及终测集）。"""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path("/Users/2488mmabd/Downloads/esm2-compositional-probe")
rng = np.random.default_rng(42)

for src_name, dst_name in (
    ("embed_input_trainval.tsv", "b3_shuffled_trainval.tsv"),
    ("embed_input_test_AB.tsv", "b3_shuffled_test_AB.tsv"),
):
    df = pd.read_csv(PROJ / "data" / src_name, sep="\t")
    shuf = []
    for s in df["sequence"].astype(str).str.upper():
        arr = list(s)
        for _ in range(10):
            rng.shuffle(arr)
            cand = "".join(arr)
            if cand != s:
                break
        assert Counter(cand) == Counter(s), "组成不一致！"
        assert cand != s, "打乱后与原序列相同！"
        shuf.append(cand)
    out_df = df[["accession", "length", "group"]].copy()
    out_df["sequence"] = shuf
    out_df = out_df[["accession", "sequence", "length", "group"]]
    out_path = PROJ / "tmp" / dst_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"[OK] wrote {out_path} ({len(out_df)} seqs, composition exact match verified)")
