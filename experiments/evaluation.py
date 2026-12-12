"""Evaluate observation policies against a prepared, finite branch tree."""

import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from statistics import mean

from experiments.verifiers import Observation


DEFAULT_POLICIES = ("always_go", "always_retry", "passive", "fixed_side", "fixed_wait", "task_fixed", "random", "adaptive", "oracle")
POLICIES = (*DEFAULT_POLICIES, "preferred_probe", "side_or_retry", "adaptive_side", "adaptive_wait",
            "confirm_go", "confirm_side")


def evaluate(dataset, output, verifier, policies, threshold, limit, metadata):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported dataset format version.")
    episodes = manifest["episodes"][:limit]
    if not episodes:
        raise ValueError("Dataset has no episodes.")
    policies = tuple(dict.fromkeys(policies))
    output.mkdir(parents=True, exist_ok=False)
    config = {**metadata, "dataset": str(dataset), "dataset_seed": manifest["seed"], "threshold": threshold,
              "policies": policies, "episode_count": len(episodes), "start_utc": datetime.now(timezone.utc).isoformat()}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    records = []
    with (output / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for episode in episodes:
            cache = {}
            for policy in policies:
                record = _run_policy(episode, dataset, policy, verifier, threshold, cache)
                stream.write(json.dumps(record) + "\n")
                records.append(record)
            stream.flush()
    tasks = sorted({record["task"] for record in records})
    summary = [
        _summarize(policy, task, [r for r in records if r["policy"] == policy and (task == "all" or r["task"] == task)])
        for task in ("all", *tasks) for policy in policies
    ]
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_policy(episode, dataset, policy, verifier, threshold, cache):
    def assess(probe):
        if probe not in cache:
            names = ("before", "post") if probe == "none" else ("before", "post", probe)
            frames = tuple((name, dataset / episode["frames"][name]) for name in names)
            cache[probe] = verifier.assess(Observation(episode["task"], episode["instruction"], frames))
        assessments.append(cache[probe])
        return cache[probe]

    assessments = []
    probe = "none"
    if policy == "oracle":
        go = episode["ready"]
    elif policy in {"always_go", "always_retry"}:
        go = policy == "always_go"
    elif policy in {"fixed_side", "fixed_wait", "task_fixed", "random"}:
        if policy == "random":
            probe = random.Random(episode["episode_id"]).choice(("side", "wait"))
        elif policy == "task_fixed":
            probe = "side" if episode["task"] == "place_close" else "wait"
        else:
            probe = policy.removeprefix("fixed_")
        go = assess(probe).score >= threshold
    else:
        guess = assess("none")
        # Keep the lower endpoint excluded even when 1 - 0.9 rounds below 0.1.
        uncertain = guess.score + threshold > 1.0 and guess.score < threshold
        if policy in ("confirm_go", "confirm_side") and guess.score >= threshold:
            probe = "wait"
        elif policy == "side_or_retry" or (policy == "confirm_side" and uncertain):
            if guess.preferred_probe == "side":
                probe = "side"
        elif policy in ("adaptive_side", "adaptive_wait") and uncertain:
            probe = policy.removeprefix("adaptive_")
        elif policy == "preferred_probe" or (policy in ("adaptive", "confirm_go") and uncertain):
            probe = guess.preferred_probe
        if probe != "none":
            go = assess(probe).score >= threshold
        else:
            go = policy != "side_or_retry" and guess.score >= threshold
    decision = "go" if go else "retry"
    continuation = episode["continuations"][probe][decision]
    return {
        "episode_id": episode["episode_id"], "layout_id": episode["layout_id"], "task": episode["task"],
        "policy": policy, "ready": episode["ready"], "probe": probe, "decision": decision,
        "success": continuation["success"], "sim_seconds": continuation["sim_seconds_since_release"],
        "observation_seconds": episode["wait_sim_seconds"] if probe == "wait" else 0.0,
        "model_calls": len(assessments), "assessments": [asdict(item) for item in assessments],
    }


def _summarize(policy, task, records):
    ready = [r for r in records if r["ready"]]
    not_ready = [r for r in records if not r["ready"]]
    released = [r for r in records if r["decision"] == "go"]
    false_go = sum(not r["ready"] for r in released)
    true_go = len(released) - false_go

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "task": task, "policy": policy, "episodes": len(records), "ready": len(ready),
        "not_ready": len(not_ready), "released": len(released), "true_releases": true_go,
        "false_releases": false_go, "retries": len(records) - len(released),
        "retries_when_ready": len(ready) - true_go,
        "false_release_rate": ratio(false_go, len(not_ready)),
        "release_risk": ratio(false_go, len(released)),
        "true_release_rate": ratio(true_go, len(ready)),
        "coverage": ratio(len(released), len(records)),
        "task_success": mean(r["success"] for r in records),
        "probes_per_episode": mean(r["probe"] != "none" for r in records),
        "model_calls_per_episode": mean(r["model_calls"] for r in records),
        "mean_observation_seconds": mean(r["observation_seconds"] for r in records),
        "mean_sim_seconds": mean(r["sim_seconds"] for r in records),
    }
