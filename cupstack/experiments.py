"""Batch runner: conditions x seeds, in parallel worker processes, resumable.

    python -m cupstack.experiments --client heuristic --conditions coarse fixed --seeds 1 2 3 4 \
        --noise --out results/pilot_heuristic --workers 4
Real-model runs (--client http) stop launching new runs once the summed API input tokens of
finished runs exceed --token-ceiling.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path


def _one(job):
    client_name, cond, seed, noise, out, image, layout, disturb, assign = job
    tag = ('_img' if image else '') + (f'_dist{int(disturb * 1000)}' if disturb else '') + ('_assign' if assign else '') + ('_six' if layout == 'pyramid6' else '')
    stem = Path(out) / f"{client_name}_{cond}_s{seed}{tag}"
    if stem.with_suffix(".json").exists():
        return json.load(open(stem.with_suffix(".json")))
    from .model_driven_stack import make_client, run
    res = run(make_client(client_name, layout), cond, seed, noise, log_path=str(stem.with_suffix(".jsonl")),
              verbose=False, image=image, layout=layout, disturb=disturb, assign=assign)
    json.dump(res, open(stem.with_suffix(".json"), "w"), indent=1)
    return res


def used_tokens(out):
    tot = 0
    for f in Path(out).glob("*.json"):
        tot += json.load(open(f)).get("api_tokens", {}).get("input", 0)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", choices=["heuristic", "http"], default="heuristic")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0, help="noise slope k; 0 = no noise")
    ap.add_argument("--image", action="store_true", help="multimodal: attach a rendered image per decision")
    ap.add_argument("--layout", default="pyramid3", choices=["pyramid3", "pyramid6"])
    ap.add_argument("--disturb", type=float, default=0.0, help="metres to shift each ungrasped cup once")
    ap.add_argument("--assign", action="store_true", help="model chooses the arm for each cup")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--token-ceiling", type=int, default=400_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a.client, c, s, a.noise, a.out, a.image, a.layout, a.disturb, a.assign)
            for s, c in itertools.product(a.seeds, a.conditions)]
    done = 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i in range(0, len(jobs), a.workers):
            if a.client == "http" and used_tokens(a.out) > a.token_ceiling:
                print(f"token ceiling reached ({used_tokens(a.out)}); stopping before job {i}")
                break
            for r in pool.map(_one, jobs[i:i + a.workers]):
                done += 1
                print(f"{r['condition']:9s} s{r['seed']} success={r['success']} cups_ok={r.get('n_cups_ok')}/{r.get('n_cups')} dec={r['n_decisions']} "
                      f"err_mm={ {c: round(v['error_m']*1000, 1) for c, v in r['cups'].items()} }", flush=True)
    print("total api input tokens in", a.out, ":", used_tokens(a.out))


if __name__ == "__main__":
    main()
