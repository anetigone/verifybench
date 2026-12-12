"""Command-line entry point for dataset generation and policy evaluation."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.evaluation import DEFAULT_POLICIES, POLICIES, evaluate
from experiments.verifiers import CenterVerifier, HeuristicVerifier, OpenAIVerifier, OpenRouterVerifier


def main():
    parser = argparse.ArgumentParser(prog="python -m experiments.pilot.main")
    commands = parser.add_subparsers(required=True, dest="command")
    generation = commands.add_parser("prepare", help="Render paired episodes and simulate each continuation.")
    generation.add_argument("--out", type=Path, default=Path("data"))
    generation.add_argument("--seed", type=int, default=27)
    generation.add_argument("--layouts-per-task", type=int, default=20)

    scoring = commands.add_parser("evaluate", help="Run verification policies on a prepared dataset.")
    scoring.add_argument("--dataset", type=Path, default=Path("data"))
    scoring.add_argument("--out", type=Path, default=Path("results"))
    scoring.add_argument("--verifier", choices=("heuristic", "center", "openrouter", "openai"),
                         default="heuristic")
    scoring.add_argument("--model")
    scoring.add_argument("--provider", help="Pin an OpenRouter inference provider slug.")
    scoring.add_argument("--threshold", type=float, default=0.8)
    scoring.add_argument("--policies", choices=POLICIES, nargs="+", default=DEFAULT_POLICIES)
    scoring.add_argument("--limit", type=int, help="Only score the first N episodes for connectivity checks.")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            if args.seed < 0 or args.layouts_per_task < 1:
                parser.error("prepare requires a nonnegative seed and at least one layout per task")
            from experiments.dataset import prepare

            manifest = prepare(args.out, args.seed, args.layouts_per_task)
            counts = Counter((episode["task"], episode["ready"]) for episode in manifest["episodes"])
            for task in sorted({task for task, _ in counts}):
                print(f"{task}: ready={counts[task, True]}, not ready={counts[task, False]}")
            print(f"Dataset: {args.out / 'manifest.json'}")
            return

        if not 0.5 < args.threshold < 1 or (args.limit is not None and args.limit < 1):
            parser.error("evaluate requires 0.5 < threshold < 1 and a positive limit, if set")
        if args.verifier == "openrouter":
            verifier = OpenRouterVerifier(args.model or "qwen/qwen3-vl-8b-instruct", args.provider)
        elif args.verifier == "openai":
            if args.provider:
                parser.error("OpenAI Platform does not take an OpenRouter --provider.")
            verifier = OpenAIVerifier(args.model or "gpt-5.4-mini-2026-03-17")
        elif args.verifier == "center":
            verifier = CenterVerifier()
        else:
            verifier = HeuristicVerifier()
        metadata = {"verifier": args.verifier, "model": None, "provider": None}
        if args.verifier in ("openrouter", "openai"):
            metadata.update(model=verifier.model, prompt_version=verifier.prompt_version,
                            provider="openai" if args.verifier == "openai" else args.provider)
        summary = evaluate(args.dataset, args.out, verifier, args.policies, args.threshold, args.limit, metadata)
        for row in summary:
            if row["task"] == "all":
                print(
                    f"{row['policy']:14s} true_go={row['true_releases']:3d} "
                    f"false_go={row['false_releases']:3d} retries={row['retries']:3d} "
                    f"success={row['task_success']:.1%} mean_sim={row['mean_sim_seconds']:.3f}s "
                    f"probes/episode={row['probes_per_episode']:.2f}"
                )
        print(f"Results: {args.out / 'metrics.json'}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"VerifyBench: {exc}\n")


if __name__ == "__main__":
    main()
