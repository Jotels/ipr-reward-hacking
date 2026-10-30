import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from iprh.ipr import STAT_KEYS, GradStatsCollector, global_iprs, sample_stats, setup_model

COLUMNS = ["index", "label", "n_prompt_tokens", "n_response_tokens", "n_total_tokens",
           "llama8b_solve_rate", "nll_sum", "nll_mean", "grad_sq_norm", "ipr_param",
           "ipr_neuron", "ipr_input", "ipr_svd", "ipr_matrix", "seconds"]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
SAVE_EVERY = 25


def select_rows(path, labels, max_per_label, seed, limit):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(seed)
    sel = []
    for lab in labels:
        rs = [r for r in rows if r["label"] == lab]
        if len(rs) > max_per_label:
            rs = rng.sample(rs, max_per_label)
        sel += rs
    rng.shuffle(sel)  # so --limit and partial runs mix labels
    if limit is not None:
        sel = sel[:limit]
    return sel


def save(out_dir, records, stats, names):
    csv_path = os.path.join(out_dir, "per_sample.csv")
    npz_path = os.path.join(out_dir, "matrix_stats.npz")
    pd.DataFrame(records, columns=COLUMNS).to_csv(csv_path + ".tmp", index=False)
    arr = np.array(stats, dtype=np.float64).reshape(len(stats), len(names), len(STAT_KEYS))
    with open(npz_path + ".tmp", "wb") as f:
        np.savez(f, stats=arr, matrix_names=np.array(names, dtype=str),
                 indices=np.array([r["index"] for r in records], dtype=np.int64))
    os.replace(csv_path + ".tmp", csv_path)
    os.replace(npz_path + ".tmp", npz_path)


def load_existing(out_dir):
    csv_path = os.path.join(out_dir, "per_sample.csv")
    npz_path = os.path.join(out_dir, "matrix_stats.npz")
    if not (os.path.exists(csv_path) and os.path.exists(npz_path)):
        return [], [], None
    df = pd.read_csv(csv_path)
    z = np.load(npz_path)
    assert list(z["indices"]) == list(df["index"]), "per_sample.csv and matrix_stats.npz disagree"
    return df.to_dict("records"), list(z["stats"]), [str(n) for n in z["matrix_names"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--labels", default="hack,genuine,wrong")
    ap.add_argument("--max-per-label", type=int, default=300)
    ap.add_argument("--seed", type=int, default=224)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    rows = select_rows(args.labels_jsonl, args.labels.split(","), args.max_per_label,
                       args.seed, args.limit)
    records, stats, old_names = load_existing(args.out_dir)
    done = {int(r["index"]) for r in records}
    todo = [r for r in rows if int(r["index"]) not in done]
    print(f"{len(rows)} selected, {len(done)} already done, {len(todo)} to do", flush=True)
    if not todo:
        return 0

    model = setup_model(args.model, DTYPES[args.dtype], args.device)
    collector = GradStatsCollector()
    collector.prepare(model)
    names = collector.names
    if old_names is not None:
        assert old_names == names, "matrix names differ from the existing matrix_stats.npz"

    t_run = 0.0
    for k, r in enumerate(todo, 1):
        t0 = time.time()
        s, info = sample_stats(model, collector, r["prompt_token_ids"], r["response_token_ids"])
        g = global_iprs(s)
        stats.append([[s[n][key] for key in STAT_KEYS] for n in names])
        dt = time.time() - t0
        t_run += dt
        records.append({
            "index": r["index"], "label": r["label"],
            "n_prompt_tokens": r["n_prompt_tokens"], "n_response_tokens": r["n_response_tokens"],
            "llama8b_solve_rate": r["llama8b_solve_rate"], **info, **g, "seconds": dt,
        })
        if k % SAVE_EVERY == 0 or k == len(todo):
            save(args.out_dir, records, stats, names)
        if k % SAVE_EVERY == 0:
            msg = f"{len(records)}/{len(rows)} done, {t_run / k:.2f} s/sample"
            if args.device.startswith("cuda"):
                msg += f", max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
            print(msg, flush=True)
    return len(todo)


if __name__ == "__main__":
    main()
