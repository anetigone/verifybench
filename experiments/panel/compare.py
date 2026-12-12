"""Matched model comparison. By default the run is strictly offline."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.mixed.evaluate import collect, observation, observation_key, read_splits, report, request_config
from experiments.panel.triples import read_triples


ROUTED_MODELS = {
    "qwen8": ("qwen/qwen3-vl-8b-instruct", "parasail"),
    "qwen30": ("qwen/qwen3-vl-30b-a3b-instruct", "deepinfra"),
    "qwen235": ("qwen/qwen3-vl-235b-a22b-instruct", "deepinfra"),
    "mistral24": ("mistralai/mistral-small-3.2-24b-instruct", "deepinfra"),
    "gemma27_ps": ("google/gemma-3-27b-it", "parasail"),
}
DIRECT_MODELS = {
    "oai41mini": ("gpt-4.1-mini-2025-04-14", None),
    "oai54mini": ("gpt-5.4-mini-2026-03-17", None),
}
MODELS = {**ROUTED_MODELS, **DIRECT_MODELS}
# USD per million uncached input, cached input, and output tokens. Estimates only.
STANDARD_PRICES = {"oai41mini": (0.40, 0.10, 1.60), "oai54mini": (0.75, 0.075, 4.50)}
PROBES = ("none", "side", "wait", "both")


def billing(tag, records):
    usage = [r["assessment"]["usage"] for r in records]
    if tag not in DIRECT_MODELS:
        return {"cost_usd": round(sum(u["cost"] for u in usage), 9)}
    input_rate, cached_rate, output_rate = STANDARD_PRICES[tag]
    prompt = sum(u["prompt_tokens"] for u in usage)
    cached = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for u in usage)
    output = sum(u["completion_tokens"] for u in usage)
    estimate = ((prompt - cached) * input_rate + cached * cached_rate + output * output_rate) / 1_000_000
    return {"cost_usd": None, "estimated_cost_usd": round(estimate, 9), "prompt_tokens": prompt,
            "cached_prompt_tokens": cached, "completion_tokens": output}


def triple_scores(episodes, answers, threshold=0.8, *, joint_only=False):
    groups = defaultdict(dict)
    for e in episodes:
        groups[e["layout_id"]][e["condition"]] = e["episode_id"]
    details = []
    for layout, variants in groups.items():
        stable, depth, slide = (variants[v] for v in ("stable", "depth", "slide"))
        for p in (() if joint_only else ("none", "side", "wait")):
            indistinguishable = {"none": (depth, slide), "side": (slide,), "wait": (depth,)}[p]
            if any(answers[stable, p] != answers[negative, p] for negative in indistinguishable):
                raise ValueError(f"Inconsistent shared observation in {layout}: {p}")
        for policy in (("both",) if joint_only else (*PROBES, "preferred")):
            probe = answers[stable, "none"].preferred_probe if policy == "preferred" else policy
            scores = {k: answers[eid, probe].score for k, eid in variants.items()}
            details.append({"layout": layout, "policy": policy, "probe": probe, "scores": scores})
    totals = {}
    for policy in (("both",) if joint_only else (*PROBES, "preferred")):
        rows = [d["scores"] for d in details if d["policy"] == policy]
        totals[policy] = {
            "layouts": len(rows),
            "true_go": sum(r["stable"] >= threshold for r in rows),
            "false_depth": sum(r["depth"] >= threshold for r in rows),
            "false_slide": sum(r["slide"] >= threshold for r in rows),
            "fully_correct": sum(r["stable"] >= threshold > max(r["depth"], r["slide"]) for r in rows),
            "strictly_ranked": sum(r["stable"] > max(r["depth"], r["slide"]) for r in rows),
        }
    return totals, details


def panel(dataset, triples, cache_root, out, pairs, tags, online, extended=False):
    splits = read_splits(dataset, pairs)
    extra = read_triples(triples, pairs)
    expected = {e["layout_id"] for e in splits["test"] if e["condition"] == "occlusion"}
    if expected != {e["layout_id"] for e in extra} or len(extra) != 3 * len(expected):
        raise ValueError("Triples do not match the selected test layouts")
    extension = [e for e in read_triples(triples) if e["layout_id"] not in expected] if extended else []
    all_results = {}
    if out.exists():
        raise FileExistsError(out)
    pending = {}
    for tag in tags:
        model, provider = MODELS[tag]
        backend = "openai" if tag in DIRECT_MODELS else "openrouter"
        cache = cache_root / ("mixed_qwen_cache" if tag == "qwen8" else f"model_cache/{tag}")
        config = request_config(model, provider, backend)
        kwargs = dict(cache=cache, model=model, provider=provider, backend=backend, offline=not online)
        answers = collect(dataset, splits, **kwargs)
        more = collect(triples, {".": extra}, probes=PROBES, **kwargs)
        totals, details = triple_scores(extra, more)
        if extension:
            joint = collect(triples, {".": extension}, probes=("both",), **kwargs)
            added, new_rows = triple_scores(extension, joint, joint_only=True)
            totals["both_extension"] = added["both"]
            totals["both_all"] = triple_scores(extra + extension, {**more, **joint}, joint_only=True)[0]["both"]
            details.extend(new_rows)
        keys = {observation_key(observation(dataset / s, e, p), config)
                for s, eps in splits.items() for e in eps for p in PROBES[:3]}
        keys.update(observation_key(observation(triples, e, p), config) for e in extra for p in PROBES)
        keys.update(observation_key(observation(triples, e, "both"), config) for e in extension)
        records = [json.loads((cache / (key + ".json")).read_text(encoding="utf-8")) for key in keys]
        if any(r["assessment"]["served_model"] != model or
               r["assessment"]["served_provider"].lower() != config["provider"] for r in records):
            raise ValueError(f"Unexpected served model or provider in {tag}")
        config.update(requests=len(keys), **billing(tag, records), cache=str(cache), verifier=backend,
                      pairs=pairs, triples=str(triples), threshold_triples=0.8)
        pending[tag] = config, answers, (totals, details)
    for tag, (config, answers, (totals, details)) in pending.items():
        print(tag, config["requests"], config.get("estimated_cost_usd", config["cost_usd"]))
        metrics = report(dataset, splits, answers, out / tag, config, 2/3)
        (out / tag / "triples.json").write_text(json.dumps(
            {"totals": totals, "layouts": details}, indent=2) + "\n", encoding="utf-8")
        all_results[tag] = {"model": config["model"], "provider": config["provider"],
                            "requests": config["requests"], "cost_usd": config["cost_usd"],
                            "selection": config["settings"]["calibrated"], "triples": totals,
                            "test": {p: groups["all"] for p, groups in metrics["test"].items()},
                            "stress": {p: groups["all"] for p, groups in metrics["stress"].items()}}
        if tag in DIRECT_MODELS:
            all_results[tag].update(backend="openai", estimated_cost_usd=config["estimated_cost_usd"])
    (out / "comparison.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/mixed_v1"))
    parser.add_argument("--triples", type=Path, default=Path("data/triples"))
    parser.add_argument("--cache-root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(ROUTED_MODELS))
    parser.add_argument("--online", action="store_true", help="Pay for missing API observations.")
    parser.add_argument("--extended", action="store_true", help="Also evaluate both probes on the remaining triples.")
    args = parser.parse_args()
    panel(args.dataset, args.triples, args.cache_root, args.out, args.pairs, args.models, args.online, args.extended)
