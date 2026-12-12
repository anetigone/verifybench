"""Run Guardian from a pinned local snapshot on anonymous two-frame requests."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


# The download commands source these same assignments in Bash.
_revisions = dict(line.split("=", 1) for line in
                  Path(__file__).with_name("revisions.sh").read_text(encoding="ascii").splitlines()
                  if line and not line.startswith("#"))
CODE_REV = _revisions["GUARDIAN_CODE"]
REVISIONS = {"vanilla": _revisions["GUARDIAN_VANILLA"], "thinking": _revisions["GUARDIAN_THINKING"]}
INPUTS = Path("data/guardian")
RESULTS = Path("results/guardian")


def checkpoint(variant):
    from huggingface_hub import snapshot_download

    try:
        folder = Path(snapshot_download(repo_id="paulpacaud/guardian-" + variant,
                                        revision=REVISIONS[variant], local_files_only=True))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing Guardian {variant} snapshot. Check HF_HOME and follow "
                                "experiments/guardian/README.md to download the pinned revision.") from exc
    index = folder / "model.safetensors.index.json"
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    has_lora = any(".lora_A." in name for name in mapping)
    if has_lora != (variant == "vanilla"):
        raise ValueError("Unexpected adapter layout in checkpoint index")
    required = {"config.json", "tokenizer_config.json", *mapping.values()}
    missing = sorted(name for name in required if not (folder / name).is_file())
    if missing:
        raise FileNotFoundError(f"Incomplete Guardian {variant} snapshot. Missing: {', '.join(missing)}")
    return folder


def build_predictor(repo, variant):
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != CODE_REV:
        raise ValueError(f"Expected Guardian-FailCot commit {CODE_REV}, found {revision}")
    sys.path.insert(0, str(repo.resolve()))
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from examples.utils.helpers import build_transform, dynamic_preprocess, parse_response
    from examples.utils.prompts import EXECUTION_IMAGE_PROMPTS, EXECUTION_INSTRUCTION
    from InternVL.internvl_chat.internvl.model.internvl_chat import InternVLChatModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This runner uses a BF16-capable CUDA GPU.")
    folder = checkpoint(variant)
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=False, local_files_only=True)
    model, loading = InternVLChatModel.from_pretrained(
        folder, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": "cuda:0"},
        use_flash_attn=False, output_loading_info=True, local_files_only=True, use_safetensors=True,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Checkpoint incompatibility: {str(loading)[:800]}")
    model.eval()
    transform = build_transform(input_size=448)
    template = EXECUTION_IMAGE_PROMPTS["single_viewpoint"] + " " + EXECUTION_INSTRUCTION[variant]

    @torch.inference_mode()
    def predict(item, root):
        images, lengths = [], []
        for digest in item["frames"]:
            with Image.open(root / "images" / (digest + ".png")) as frame:
                patches = dynamic_preprocess(frame.convert("RGB"), image_size=448,
                                             use_thumbnail=model.config.use_thumbnail, max_num=3)
            lengths.append(len(patches))
            images.extend(transform(patch) for patch in patches)
        text = template.replace("{TASK}", item["task"]).replace("{SUBTASK}", item["subtask"])
        raw = model.chat(tokenizer=tokenizer, pixel_values=torch.stack(images).to("cuda", torch.bfloat16),
                         question=text, num_patches_list=lengths, verbose=False,
                         generation_config={"do_sample": False, "num_beams": 1, "max_new_tokens": 1024})
        parsed = parse_response(raw)
        if type(parsed["answer"]) is not bool:
            raise ValueError(f"No Boolean decision for {item['key']}. Do not score incomplete output.")
        return {"answer": parsed["answer"], "category": parsed["category"],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    return predict


def key_for(task, subtask, frames):
    return hashlib.sha256(json.dumps([task, subtask, frames]).encode()).hexdigest()


def request_digest(keys):
    """Fingerprint the set of input prompts and PNGs independently of request order."""
    return hashlib.sha256("".join(sorted(keys)).encode("ascii")).hexdigest()


def inputs(root):
    manifest = root / "requests.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest}. Generate data/mixed_v1 first, then run "
            f'python -m experiments.guardian.jobs export --out "{root}" or specify --inputs.'
        )
    jobs = json.loads(manifest.read_text(encoding="utf-8"))
    if not jobs or len({item["key"] for item in jobs}) != len(jobs):
        raise ValueError("Expected a nonempty list of distinct requests")
    checked = set()
    for item in jobs:
        if len(item["frames"]) != 2 or item["key"] != key_for(item["task"], item["subtask"], item["frames"]):
            raise ValueError("Invalid input record")
        for h in item["frames"]:
            if h not in checked:
                if len(h) != 64 or not all(c in "0123456789abcdef" for c in h):
                    raise ValueError("Invalid frame identifier")
                if hashlib.sha256((root / "images" / (h + ".png")).read_bytes()).hexdigest() != h:
                    raise ValueError(f"Frame mismatch: {h}")
                checked.add(h)
    return jobs


def run(root, repo, variant, limit=None, check=False, *, output_dir):
    jobs = inputs(root)
    keys = {j["key"] for j in jobs}
    print(f"Validated {len(jobs)} unique two-frame requests.", flush=True)
    print(f"Request set SHA-256: {request_digest(keys)}", flush=True)
    if check:
        return
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    out = output_dir / f"answers-{variant}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if (row["variant"] != variant or row["revision"] != REVISIONS[variant] or row["code"] != CODE_REV
                    or type(row["answer"]) is not bool or row["key"] not in keys or row["key"] in done):
                raise ValueError("Incompatible previous run")
            done.add(row["key"])
    pending = [j for j in jobs[:limit] if j["key"] not in done]
    if not pending:
        print(f"All selected requests already completed in {out}.")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    predict = build_predictor(repo, variant)
    with out.open("a", encoding="utf-8") as stream:
        for j in pending:
            result = predict(j, root)
            row = dict(result, key=j["key"], variant=variant, revision=REVISIONS[variant], code=CODE_REV)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            done.add(j["key"])
            print(f"{len(done)}/{len(jobs)} peak allocated {result['peak_allocated_bytes']/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("third_party/Guardian-FailCot"))
    parser.add_argument("--inputs", type=Path, default=INPUTS, help="Directory with requests.json and images/")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--variant", choices=REVISIONS, default="vanilla")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check", action="store_true", help="Validate only the requests and images with Python stdlib.")
    args = parser.parse_args()
    run(args.inputs, args.repo, args.variant, args.limit, args.check, output_dir=args.output_dir)
