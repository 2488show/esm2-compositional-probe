import argparse
import base64
import json
import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer

REPO = "biohub/esm2_t6_8M_UR50D"
REV = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK"
MAX_LEN = 1024
LAYER = 6


@torch.no_grad()
def compute_vec(device: str):
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModel.from_pretrained(REPO, revision=REV).to(device).eval()

    seqs = [SEQ.upper()]
    assert len(seqs[0]) == 60
    enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
    for s, ids in zip(seqs, enc["input_ids"]):
        n = int((ids != tok.pad_token_id).sum())
        assert n == min(len(s), MAX_LEN - 2) + 2, f"unexpected token count: {n}"
        assert n == 62, f"expected 62 tokens, got {n}"

    enc = {k: v.to(device) for k, v in enc.items()}
    out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states
    assert len(hs) == 7, f"expected 7 hidden states, got {len(hs)}"
    hs_last_eq = bool(torch.allclose(hs[-1], out.last_hidden_state, atol=1e-6))
    hs_last_max_diff = float((hs[-1] - out.last_hidden_state).abs().max().item())

    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0
    mask[torch.arange(mask.size(0), device=device), enc["attention_mask"].sum(1) - 1] = 0
    active_tokens = int(mask.sum().item())
    assert active_tokens == 60, f"expected 60 active tokens, got {active_tokens}"

    mask_f = mask.unsqueeze(-1).to(hs[0].dtype)
    vec = ((hs[LAYER] * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)).float().cpu().numpy()
    assert vec.shape == (1, 320), f"unexpected shape: {vec.shape}"
    assert not np.isnan(vec).any(), "NaN detected"
    assert not (vec == 0).all(axis=1).any(), "all-zero row detected"

    return vec[0], {
        "device": device,
        "dtype": str(hs[LAYER].dtype),
        "active_tokens": active_tokens,
        "hs_last_eq": hs_last_eq,
        "hs_last_max_diff": hs_last_max_diff,
        "first5": [float(x) for x in vec[0][:5]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--out-prefix", default="")
    ap.add_argument("--print-b64", action="store_true")
    args = ap.parse_args()

    sha = HfApi().model_info(REPO).sha
    result = {
        "repo": REPO,
        "expected_rev": REV,
        "actual_sha": sha,
        "sha_match": sha == REV,
        "torch_version": torch.__version__,
        "vectors": {},
        "meta": {},
    }

    for dev in args.devices:
        vec, meta = compute_vec(dev)
        result["meta"][dev] = meta
        if args.out_prefix:
            np.save(f"{args.out_prefix}_{dev}.npy", vec)
        if args.print_b64:
            result["vectors"][dev] = base64.b64encode(vec.astype(np.float32).tobytes()).decode("ascii")

    print("RESULT_JSON:" + json.dumps(result))


if __name__ == "__main__":
    main()
