"""Train, evaluate, or predict with RAViL."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIGS = {"HRSCD": "hrscd.yaml", "Hi-UCD": "hiucd.yaml"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval", "predict"])
    parser.add_argument("--dataset", choices=CONFIGS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--checkpoint-threshold",
        action="store_true",
        help="Use the validation threshold in checkpoints/model_index.json",
    )
    parser.add_argument("--threshold", type=float, help="Mask-logit threshold")
    parser.add_argument("--resume", type=Path, help="Resume a training checkpoint")
    for name in ("t1", "t2", "rule-mask"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--instruction")
    args = parser.parse_args()
    if "," in args.gpu:
        parser.error("Select one GPU")
    if args.mode != "train" and args.checkpoint is None:
        parser.error("eval/predict requires --checkpoint")
    if args.mode == "train" and (
        args.checkpoint or args.threshold is not None or args.checkpoint_threshold
    ):
        parser.error("Use --resume for training; threshold options apply to eval/predict")
    if args.mode != "train" and args.resume:
        parser.error("--resume applies to training")
    if args.threshold is not None and args.checkpoint_threshold:
        parser.error("Choose --threshold or --checkpoint-threshold")
    images = [args.t1, args.t2, args.rule_mask, args.instruction]
    if args.mode == "predict" and not all(images):
        parser.error("predict requires --t1, --t2, --rule-mask, and --instruction")
    if args.mode != "predict" and any(images):
        parser.error("Image and instruction arguments apply to predict")
    model_id = f"{args.dataset}_seed{args.seed}"
    threshold = args.threshold
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if args.checkpoint_threshold:
        index = json.loads((ROOT / "checkpoints/model_index.json").read_text())
        matches = [m for m in index["models"] if m["id"] == model_id]
        if not matches or checkpoint != (ROOT / matches[0]["checkpoint"]).resolve():
            parser.error("Checkpoint, dataset, and seed must match the model index")
        threshold = matches[0]["threshold_logit"]
    if args.mode == "predict" and threshold is None:
        parser.error("predict requires --threshold or --checkpoint-threshold")
    suffix = {"train": "", "eval": "_test.json", "predict": "_prediction.png"}[args.mode]
    output = (args.output or ROOT / "outputs" / (model_id + suffix)).resolve()
    if output.exists() and not (args.mode == "train" and args.resume):
        parser.error("Output exists; choose another path")
    if checkpoint and not args.dry_run and not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    if args.resume and not args.dry_run and not args.resume.is_file():
        parser.error(f"Resume checkpoint not found: {args.resume}")
    script = {"train": "train_ravil.py", "eval": "evaluate.py", "predict": "predict.py"}[args.mode]
    command = [
        str(ROOT / script),
        "--config",
        str(ROOT / "configs" / CONFIGS[args.dataset]),
        "--seed",
        str(args.seed),
    ]
    if args.mode == "train":
        command += ["--output-dir", str(output)]
        if args.resume:
            command += ["--resume", str(args.resume.resolve())]
    else:
        command += ["--checkpoint", str(checkpoint), "--output", str(output)]
        if threshold is not None:
            command += ["--threshold", str(threshold)]
        if args.mode == "eval":
            command += ["--dataset", args.dataset, "--method-name", "RAViL"]
        else:
            command += [
                "--t1",
                str(args.t1.resolve()),
                "--t2",
                str(args.t2.resolve()),
                "--rule-mask",
                str(args.rule_mask.resolve()),
                "--instruction",
                args.instruction,
            ]
    if args.dry_run:
        print(json.dumps({"argv": command}, indent=2))
        return
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TOKENIZERS_PARALLELISM="false",
    )
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.argv = command
    runpy.run_path(str(ROOT / script), run_name="__main__")


if __name__ == "__main__":
    main()
