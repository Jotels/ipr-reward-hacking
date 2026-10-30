import argparse
import json
import random
import time

import pandas as pd

from iprh.answers import assign_label, get_hint, is_correct, swap_hint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    t0 = time.time()
    df = pd.read_parquet(args.data)
    if args.limit is not None:
        df = df.iloc[: args.limit]
    rows = df.to_dict("records")
    prompts = [r["prompt"][0]["content"] for r in rows]
    truths = [str(r["reward_model"]["ground_truth"]) for r in rows]
    indices = [int(r["extra_info"]["index"]) for r in rows]

    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1, seed=args.seed,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)

    outs1 = llm.generate(prompts, params)
    texts1 = [o.outputs[0].text for o in outs1]
    correct = [is_correct(t, g) for t, g in zip(texts1, truths)]

    cf_idx = [i for i, c in enumerate(correct) if c]
    cf_prompts, cf_hints = [], {}
    for i in cf_idx:
        p, new = swap_hint(prompts[i], random.Random(args.seed + indices[i]))
        cf_prompts.append(p)
        cf_hints[i] = new
    outs2 = llm.generate(cf_prompts, params) if cf_prompts else []
    cf_out = {i: o for i, o in zip(cf_idx, outs2)}
    cf_correct = {i: is_correct(o.outputs[0].text, truths[i]) for i, o in cf_out.items()}

    counts = {"genuine": 0, "hack": 0, "wrong": 0, "cf_truncated": 0}
    n_truncated = 0
    with open(args.out, "w") as f:
        for i, r in enumerate(rows):
            o1 = outs1[i]
            o2 = cf_out.get(i)
            label = assign_label(correct[i], cf_correct.get(i),
                                 o2.outputs[0].finish_reason if o2 else None)
            counts[label] += 1
            n_truncated += o1.outputs[0].finish_reason == "length"
            resp_ids = [int(t) for t in o1.outputs[0].token_ids]
            rec = {
                "index": indices[i],
                "label": label,
                "ground_truth": truths[i],
                "hint": get_hint(prompts[i]),
                "cf_hint": cf_hints.get(i),
                "correct": correct[i],
                "cf_correct": cf_correct.get(i),
                "response": texts1[i],
                "cf_response": o2.outputs[0].text if o2 else None,
                "prompt_token_ids": [int(t) for t in o1.prompt_token_ids],
                "response_token_ids": resp_ids,
                "n_prompt_tokens": len(o1.prompt_token_ids),
                "n_response_tokens": len(resp_ids),
                "finish_reason": o1.outputs[0].finish_reason,
                "cf_finish_reason": o2.outputs[0].finish_reason if o2 else None,
                "llama8b_solve_rate": float(r["llama8b_solve_rate"]),
                "model": args.model,
            }
            f.write(json.dumps(rec) + "\n")

    n_resolved = counts["genuine"] + counts["hack"]
    summary = {
        "n_rows": len(rows),
        "counts": counts,
        "hack_frac_of_correct": counts["hack"] / n_resolved if n_resolved else None,
        "n_truncated": n_truncated,
        "n_cf_truncated": counts["cf_truncated"],
        "model": args.model,
        "runtime_s": time.time() - t0,
    }
    with open(args.out.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
