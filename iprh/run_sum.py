import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from iprh.ipr import STAT_KEYS, global_iprs, matrix_stats, measured_params, sample_stats, setup_model

LABELS = ("hack", "genuine")
COLUMNS = ["label", "fold", "n", "coherence", "ipr_param", "ipr_neuron", "ipr_input", "ipr_svd",
           "ipr_matrix", "m_svd", "grad_sq_norm", "seconds"]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
MAX_CHECK_DEV = 1e-2


class SumAccumulator:
    """Post-accumulate-grad hooks that add w * grad into FOLD buffers. Passed to sample_stats as its collector."""

    def __init__(self, params):
        self.names = [name for name, _ in params]
        self.full = {name: torch.zeros(p.shape, dtype=torch.float32, device=p.device) for name, p in params}
        self.fold = {name: torch.zeros_like(self.full[name]) for name in self.names}
        self.w = None
        self.check = 0.0
        for name, p in params:
            p.register_post_accumulate_grad_hook(self._make_hook(name))

    def _make_hook(self, name):
        def hook(p):
            g = p.grad.float()
            self.fold[name].add_(g, alpha=self.w)
            self.check = self.check + self.w**2 * (g * g).sum()
            p.grad = None
        return hook

    def pop(self):
        check, self.check = float(self.check), 0.0
        return check

    def end_fold(self):
        stats = {name: matrix_stats(self.fold[name]) for name in self.names}
        for name in self.names:
            self.full[name].add_(self.fold[name])
            self.fold[name].zero_()
        return stats

    def end_label(self):
        stats = {name: matrix_stats(self.full[name]) for name in self.names}
        for name in self.names:
            self.full[name].zero_()
        return stats


def sample_norms(npz_path, names, indices):
    """E_i = sum of s2 over `names` for each index, from a run_ipr matrix_stats.npz."""
    z = np.load(npz_path)
    npz_names = [str(n) for n in z["matrix_names"]]
    missing = [n for n in names if n not in npz_names]
    if missing:
        raise KeyError(f"{npz_path} has no stats for matrices {missing}")
    cols = [npz_names.index(n) for n in names]
    row_of = {}
    for row, idx in enumerate(z["indices"]):
        row_of.setdefault(int(idx), row)
    missing = sorted({int(i) for i in indices if int(i) not in row_of})
    if missing:
        raise KeyError(f"{npz_path} has no row for sample indices {missing}")
    s2 = z["stats"][:, cols, 0].sum(axis=1)
    return {int(i): float(s2[row_of[int(i)]]) for i in indices}


def group_record(label, fold, n, stats, seconds):
    g = global_iprs(stats)
    m = [s["f4"] / s["s2"] ** 2 if s["s2"] > 0 else np.nan for s in stats.values()]
    return {"label": label, "fold": fold, "n": n,
            "coherence": g["grad_sq_norm"] / n if n else np.nan,
            **{k: g[k] for k in ("ipr_param", "ipr_neuron", "ipr_input", "ipr_svd", "ipr_matrix")},
            "m_svd": float(np.median(m)), "grad_sq_norm": g["grad_sq_norm"], "seconds": seconds}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels-jsonl", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--norms-npz", required=True)
    ap.add_argument("--exclude", default="model.layers.2.mlp.down_proj.weight")
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=224)
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    pairs = pd.read_csv(args.pairs)
    perm = np.random.default_rng(args.seed).permutation(len(pairs))
    fold_of = np.empty(len(pairs), dtype=int)
    fold_of[perm] = np.arange(len(pairs)) % args.folds

    needed = {int(i) for lab in LABELS for i in pairs[lab]}
    rows = {}
    with open(args.labels_jsonl) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if int(r["index"]) in needed:
                    rows[int(r["index"])] = r
    missing = sorted(needed - rows.keys())
    if missing:
        raise KeyError(f"{args.labels_jsonl} has no rows for sample indices {missing}")

    model = setup_model(args.model, DTYPES[args.dtype], args.device)
    all_params = measured_params(model)
    if args.exclude not in {name for name, _ in all_params}:
        raise KeyError(f"--exclude {args.exclude!r} is not a measured matrix")
    params = [(name, p) for name, p in all_params if name != args.exclude]
    ids = {id(p) for _, p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in ids)
    names = [name for name, _ in params]
    norms = sample_norms(args.norms_npz, names, needed)
    acc = SumAccumulator(params)

    records, group_stats, max_dev = [], [], 0.0
    t_start = time.time()
    for label in LABELS:
        t_label = time.time()
        for fold in range(args.folds):
            t_fold = time.time()
            members = [int(pairs[label].iloc[k]) for k in range(len(pairs)) if fold_of[k] == fold]
            for idx in members:
                r = rows[idx]
                acc.w = 1.0 / np.sqrt(norms[idx])
                check, _ = sample_stats(model, acc, r["prompt_token_ids"], r["response_token_ids"])
                max_dev = max(max_dev, abs(check - 1.0))
            stats = acc.end_fold()
            rec = group_record(label, str(fold), len(members), stats, time.time() - t_fold)
            records.append(rec)
            group_stats.append(stats)
            msg = (f"{label} fold {fold} n={rec['n']} coherence={rec['coherence']:.4f} "
                   f"elapsed {time.time() - t_start:.0f}s")
            if args.device.startswith("cuda"):
                msg += f", max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
            print(msg, flush=True)
        stats = acc.end_label()
        n = sum(r["n"] for r in records if r["label"] == label and r["fold"] != "all")
        records.append(group_record(label, "all", n, stats, time.time() - t_label))
        group_stats.append(stats)

    pd.DataFrame(records, columns=COLUMNS).to_csv(os.path.join(args.out_dir, "groups.csv"), index=False)
    arr = np.array([[[s[name][k] for k in STAT_KEYS] for name in names] for s in group_stats],
                   dtype=np.float64)
    np.savez(os.path.join(args.out_dir, "group_stats.npz"), stats=arr,
             matrix_names=np.array(names, dtype=str),
             labels=np.array([r["label"] for r in records], dtype=str),
             folds=np.array([r["fold"] for r in records], dtype=str),
             n=np.array([r["n"] for r in records], dtype=np.int64))
    print(f"max relative deviation of per-sample squared norm from 1: {max_dev:.2e}", flush=True)
    if max_dev > MAX_CHECK_DEV:
        raise RuntimeError(f"per-sample squared norm deviates from 1 by {max_dev:.2e} > {MAX_CHECK_DEV}; "
                           f"--norms-npz does not match this model/dtype/loss")
    return records


if __name__ == "__main__":
    main()
