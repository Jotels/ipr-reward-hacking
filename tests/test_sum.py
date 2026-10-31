import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import transformers

from iprh import run_ipr, run_sum
from iprh.ipr import STAT_KEYS, matrix_stats, measured_params, setup_model

VOCAB = 97
EXCLUDE = "model.layers.0.mlp.down_proj.weight"
PAIRS = [(100, 101), (102, 103), (104, 105)]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg = transformers.Qwen2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=False, attention_dropout=0.0)
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("sum")
    model_dir = root / "tiny"
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(model_dir)

    g = torch.Generator().manual_seed(1)
    rows = {}
    jsonl = root / "labels.jsonl"
    with open(jsonl, "w") as f:
        for i in range(6):
            p = torch.randint(0, VOCAB, (5 + i,), generator=g).tolist()
            r = torch.randint(0, VOCAB, (3 + i,), generator=g).tolist()
            rec = {"index": 100 + i, "label": "hack" if i % 2 == 0 else "genuine",
                   "prompt_token_ids": p, "response_token_ids": r, "n_prompt_tokens": len(p),
                   "n_response_tokens": len(r), "llama8b_solve_rate": 0.5}
            rows[100 + i] = rec
            f.write(json.dumps(rec) + "\n")
    run_ipr.main(["--model", str(model_dir), "--labels-jsonl", str(jsonl), "--out-dir", str(root / "ipr"),
                  "--dtype", "fp32", "--device", "cpu"])
    return {"root": root, "model_dir": str(model_dir), "jsonl": str(jsonl), "rows": rows,
            "npz": str(root / "ipr" / "matrix_stats.npz")}


def run(setup, name, pairs, folds):
    pairs_csv = setup["root"] / f"{name}.csv"
    pd.DataFrame(pairs, columns=["hack", "genuine"]).to_csv(pairs_csv, index=False)
    out = setup["root"] / name
    run_sum.main(["--model", setup["model_dir"], "--labels-jsonl", setup["jsonl"], "--pairs", str(pairs_csv),
                  "--norms-npz", setup["npz"], "--exclude", EXCLUDE, "--folds", str(folds),
                  "--device", "cpu", "--out-dir", str(out)])
    return pd.read_csv(out / "groups.csv", dtype={"fold": str}), np.load(out / "group_stats.npz")


def unit_grads(setup):
    """Each sample's full gradient over the non-excluded matrices, scaled to unit norm. No hooks."""
    model = setup_model(setup["model_dir"], torch.float32, "cpu", grad_checkpointing=False)
    params = [(n, p) for n, p in measured_params(model) if n != EXCLUDE]
    ids = {id(p) for _, p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in ids)
    out = {}
    for idx, r in setup["rows"].items():
        prompt, response = r["prompt_token_ids"], r["response_token_ids"]
        P = len(prompt)
        hidden = model.model(input_ids=torch.tensor([prompt + response])).last_hidden_state
        logits = model.lm_head(hidden[:, P - 1 : -1]).float()
        F.cross_entropy(logits.view(-1, VOCAB), torch.tensor(response), reduction="sum").backward()
        grads = {n: p.grad.detach().double().clone() for n, p in params}
        norm = sum(float((g**2).sum()) for g in grads.values()) ** 0.5
        out[idx] = {n: g / norm for n, g in grads.items()}
        model.zero_grad(set_to_none=True)
    return out, [n for n, _ in params]


def test_matches_brute_force(setup):
    folds = 2
    df, z = run(setup, "brute", PAIRS, folds)
    grads, names = unit_grads(setup)
    assert list(z["matrix_names"]) == names
    perm = np.random.default_rng(224).permutation(len(PAIRS))
    fold_of = np.empty(len(PAIRS), dtype=int)
    fold_of[perm] = np.arange(len(PAIRS)) % folds
    expected = []
    for li, label in enumerate(run_sum.LABELS):
        members = {str(f): [p[li] for k, p in enumerate(PAIRS) if fold_of[k] == f] for f in range(folds)}
        members["all"] = [p[li] for p in PAIRS]
        for fold, idxs in members.items():
            S = {n: sum(grads[i][n] for i in idxs) for n in names}
            expected.append((label, fold, len(idxs), {n: matrix_stats(S[n]) for n in names}))
    assert len(df) == len(expected) == 2 * (folds + 1)
    for label, fold, n, stats in expected:
        row = np.flatnonzero((z["labels"] == label) & (z["folds"] == fold))
        assert len(row) == 1
        assert z["n"][row[0]] == n
        want = np.array([[stats[name][k] for k in STAT_KEYS] for name in names])
        np.testing.assert_allclose(z["stats"][row[0]], want, rtol=1e-5, err_msg=f"{label} {fold}")
        csv_row = df[(df["label"] == label) & (df["fold"] == fold)].iloc[0]
        np.testing.assert_allclose(csv_row["coherence"], sum(s["s2"] for s in stats.values()) / n, rtol=1e-5)


def test_one_fold_equals_all(setup):
    df, z = run(setup, "onefold", PAIRS, 1)
    for label in run_sum.LABELS:
        a = np.flatnonzero((z["labels"] == label) & (z["folds"] == "0"))[0]
        b = np.flatnonzero((z["labels"] == label) & (z["folds"] == "all"))[0]
        np.testing.assert_allclose(z["stats"][a], z["stats"][b], rtol=1e-6)
        assert z["n"][a] == z["n"][b] == 3


def test_repeated_index_coherence(setup):
    df, _ = run(setup, "repeat", [(100, 101), (100, 103), (100, 105)], 8)
    c = df[(df["label"] == "hack") & (df["fold"] == "all")]["coherence"].iloc[0]
    np.testing.assert_allclose(c, 3.0, rtol=1e-5)


def test_excluded_not_measured(setup):
    _, z = run(setup, "excl", PAIRS, 1)
    names = list(z["matrix_names"])
    assert EXCLUDE not in names
    assert len(names) == 2 * 7 - 1
