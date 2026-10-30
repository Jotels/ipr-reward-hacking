import math

import torch
import torch.nn.functional as F

STAT_KEYS = ("s2", "s4", "r2", "c2", "f4")
IPR_KEYS = ("ipr_param", "ipr_neuron", "ipr_input", "ipr_svd", "ipr_matrix")


def matrix_stats(G):
    G = G.detach().float()
    n = float(torch.linalg.vector_norm(G))
    if n == 0:
        return {k: 0.0 for k in STAT_KEYS}
    Gn = G / n
    Gn2 = Gn * Gn
    M = Gn @ Gn.T if G.shape[0] <= G.shape[1] else Gn.T @ Gn
    n4 = n**4
    return {
        "s2": n**2,
        "s4": n4 * float((Gn2 * Gn2).sum()),
        "r2": n4 * float(Gn2.sum(dim=1).pow(2).sum()),
        "c2": n4 * float(Gn2.sum(dim=0).pow(2).sum()),
        "f4": n4 * float((M * M).sum()),
    }


def global_iprs(stats):
    E = sum(s["s2"] for s in stats.values())
    out = {"grad_sq_norm": E}
    if E == 0:
        out.update({k: math.nan for k in IPR_KEYS})
        return out
    E2 = E**2
    out["ipr_param"] = sum(s["s4"] for s in stats.values()) / E2
    out["ipr_neuron"] = sum(s["r2"] for s in stats.values()) / E2
    out["ipr_input"] = sum(s["c2"] for s in stats.values()) / E2
    out["ipr_svd"] = sum(s["f4"] for s in stats.values()) / E2
    out["ipr_matrix"] = sum(s["s2"] ** 2 for s in stats.values()) / E2
    return out


def measured_params(model):
    ids = {id(m.weight) for m in model.model.layers.modules() if isinstance(m, torch.nn.Linear)}
    return [(name, p) for name, p in model.named_parameters() if id(p) in ids and p.dim() == 2]


class GradStatsCollector:
    def __init__(self):
        self.stats = {}
        self.names = []
        self.handles = []

    def prepare(self, model):
        params = measured_params(model)
        ids = {id(p) for _, p in params}
        for p in model.parameters():
            p.requires_grad_(id(p) in ids)
        for name, p in params:
            self.handles.append(p.register_post_accumulate_grad_hook(self._make_hook(name)))
        self.names = [name for name, _ in params]

    def _make_hook(self, name):
        def hook(p):
            self.stats[name] = matrix_stats(p.grad)
            p.grad = None
        return hook

    def pop(self):
        stats, self.stats = self.stats, {}
        return stats


def sample_stats(model, collector, prompt_ids, response_ids, loss_scale=1.0):
    device = next(model.parameters()).device
    P, R = len(prompt_ids), len(response_ids)
    input_ids = torch.tensor([list(prompt_ids) + list(response_ids)], device=device)
    targets = torch.tensor(list(response_ids), device=device)
    hidden = model.model(input_ids=input_ids).last_hidden_state
    h = hidden[:, P - 1 : P + R - 1]
    logits = model.lm_head(h).float()
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets, reduction="sum")
    (loss * loss_scale).backward()
    stats = collector.pop()
    nll = loss.item()
    info = {"nll_sum": nll, "nll_mean": nll / R if R else math.nan, "n_total_tokens": P + R}
    return stats, info


def setup_model(path, dtype, device, grad_checkpointing=True):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    model.config.use_cache = False
    model.train()
    assert model.config.attention_dropout == 0
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model
