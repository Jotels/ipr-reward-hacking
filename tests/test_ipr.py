import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import transformers

from iprh import run_ipr
from iprh.ipr import (IPR_KEYS, STAT_KEYS, GradStatsCollector, global_iprs, measured_params,
                      sample_stats, setup_model)

VOCAB = 97


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    cfg = transformers.Qwen2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=False, attention_dropout=0.0)
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny")
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, VOCAB, (7,), generator=g).tolist()
    response = torch.randint(0, VOCAB, (9,), generator=g).tolist()
    return prompt, response


def load(model_dir, grad_checkpointing=True):
    model = setup_model(model_dir, torch.float32, "cpu", grad_checkpointing=grad_checkpointing)
    collector = GradStatsCollector()
    collector.prepare(model)
    return model, collector


def brute_force_stats(G):
    G = G.detach().double().numpy()
    sv = np.linalg.svd(G, compute_uv=False)
    return {"s2": (G**2).sum(), "s4": (G**4).sum(), "r2": ((G**2).sum(1) ** 2).sum(),
            "c2": ((G**2).sum(0) ** 2).sum(), "f4": (sv**4).sum()}


def assert_stats_close(a, b, rtol):
    assert a.keys() == b.keys()
    for name in a:
        for k in STAT_KEYS:
            np.testing.assert_allclose(a[name][k], b[name][k], rtol=rtol, err_msg=f"{name} {k}")


def test_matches_brute_force(model_dir, ids):
    prompt, response = ids
    model = setup_model(model_dir, torch.float32, "cpu", grad_checkpointing=False)
    params = measured_params(model)
    measured = {id(p) for _, p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in measured)
    P = len(prompt)
    hidden = model.model(input_ids=torch.tensor([prompt + response])).last_hidden_state
    logits = model.lm_head(hidden[:, P - 1 : -1]).float()
    F.cross_entropy(logits.view(-1, VOCAB), torch.tensor(response), reduction="sum").backward()
    brute = {name: brute_force_stats(p.grad) for name, p in params}

    model, collector = load(model_dir)
    streamed, _ = sample_stats(model, collector, prompt, response)
    assert len(streamed) == 2 * 7
    assert_stats_close(streamed, brute, rtol=1e-5)
    g_s, g_b = global_iprs(streamed), global_iprs(brute)
    for k in IPR_KEYS + ("grad_sq_norm",):
        np.testing.assert_allclose(g_s[k], g_b[k], rtol=1e-5)


def test_grad_checkpointing_same(model_dir, ids):
    a, _ = sample_stats(*load(model_dir, grad_checkpointing=True), *ids)
    b, _ = sample_stats(*load(model_dir, grad_checkpointing=False), *ids)
    assert_stats_close(a, b, rtol=1e-5)


def test_scale_invariance(model_dir, ids):
    model, collector = load(model_dir)
    a = global_iprs(sample_stats(model, collector, *ids)[0])
    b = global_iprs(sample_stats(model, collector, *ids, loss_scale=7.0)[0])
    for k in IPR_KEYS:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-6)
    np.testing.assert_allclose(b["grad_sq_norm"], 49 * a["grad_sq_norm"], rtol=1e-5)


def test_rank1(model_dir, ids):
    model, collector = load(model_dir)
    stats, _ = sample_stats(model, collector, ids[0][:1], ids[1][:1])
    for name, s in stats.items():
        assert s["s2"] > 0, name
        np.testing.assert_allclose(s["f4"], s["s2"] ** 2, rtol=1e-5, err_msg=name)


def test_bounds(model_dir, ids):
    model, collector = load(model_dir)
    stats, _ = sample_stats(model, collector, *ids)
    shapes = [p.shape for _, p in measured_params(model)]
    n = {"ipr_param": sum(o * i for o, i in shapes),
         "ipr_neuron": sum(o for o, _ in shapes),
         "ipr_input": sum(i for _, i in shapes),
         "ipr_svd": sum(min(o, i) for o, i in shapes),
         "ipr_matrix": len(shapes)}
    g = global_iprs(stats)
    for k in IPR_KEYS:
        assert 1 / n[k] * (1 - 1e-6) <= g[k] <= 1 + 1e-6, (k, g[k], n[k])


def test_no_grads_left_and_frozen(model_dir, ids):
    model, collector = load(model_dir)
    sample_stats(model, collector, *ids)
    measured = {id(p) for _, p in measured_params(model)}
    for name, p in model.named_parameters():
        assert p.grad is None, name
        assert p.requires_grad == (id(p) in measured), name
    assert not model.model.embed_tokens.weight.requires_grad
    assert not model.lm_head.weight.requires_grad
    assert not model.model.norm.weight.requires_grad
    assert not model.model.layers[0].input_layernorm.weight.requires_grad


def test_run_ipr_end_to_end(model_dir, tmp_path):
    g = torch.Generator().manual_seed(1)
    jsonl = tmp_path / "labels.jsonl"
    with open(jsonl, "w") as f:
        for i, label in enumerate(["hack", "genuine", "wrong", "hack"]):
            p = torch.randint(0, VOCAB, (5 + i,), generator=g).tolist()
            r = torch.randint(0, VOCAB, (3 + i,), generator=g).tolist()
            f.write(json.dumps({"index": 100 + i, "label": label, "prompt_token_ids": p,
                                "response_token_ids": r, "n_prompt_tokens": len(p),
                                "n_response_tokens": len(r), "llama8b_solve_rate": 0.5}) + "\n")
    out = tmp_path / "out"
    argv = ["--model", model_dir, "--labels-jsonl", str(jsonl), "--out-dir", str(out),
            "--dtype", "fp32", "--device", "cpu"]
    assert run_ipr.main(argv) == 4
    df = pd.read_csv(out / "per_sample.csv")
    assert list(df.columns) == run_ipr.COLUMNS
    assert len(df) == 4 and set(df["label"]) == {"hack", "genuine", "wrong"}
    z = np.load(out / "matrix_stats.npz")
    assert z["stats"].shape == (4, 14, 5)
    assert z["matrix_names"].shape == (14,)
    assert list(z["indices"]) == list(df["index"])
    assert run_ipr.main(argv) == 0
