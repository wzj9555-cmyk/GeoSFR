"""Run the GeoSFR SR25 reproduction workflow."""

import argparse
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "shanghai.yaml"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Shanghai experiment YAML")
    parser.add_argument("--device", default="cuda", help="PyTorch device for model execution")
    commands = parser.add_subparsers(dest="command", required=True)

    teacher = commands.add_parser("prepare-teacher", help="extract aligned DINOv2 tokens")
    teacher.add_argument("--output", type=Path, required=True)

    prepare = commands.add_parser("prepare", help="align teacher features and map labels at 2.5 m")
    prepare.add_argument("--teacher-cache", type=Path, required=True)
    prepare.add_argument("--cache", type=Path, required=True)

    train = commands.add_parser("train", help="train one SR25 run")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--runs", type=Path, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--smoke", action="store_true", help="train for one epoch on a few windows")

    evaluate = commands.add_parser("evaluate", help="evaluate configured seeds on the spatial test split")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--runs", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--smoke", action="store_true", help="evaluate the first seed on a few windows")

    infer = commands.add_parser("infer", help="export a 128-band 2.5 m GeoTIFF")
    infer.add_argument("--run", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--window", type=int, nargs=4, metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
                       help="optional window in the cropped 10 m Tessera grid")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    from .io import load_config

    config = load_config(args.config)
    if args.command == "prepare":
        from .dataset import prepare

        prepare(config, args.teacher_cache, args.cache)
        return

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.command == "prepare-teacher":
        from .teacher import prepare_teacher

        prepare_teacher(config, args.output, device)
    elif args.command == "train":
        from .training import train

        if args.seed not in config["training"]["seeds"]:
            parser.error("Seed must appear in training.seeds")
        train(config, args.cache, args.runs / str(args.seed), args.seed, device, args.smoke)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        evaluate(config, args.cache, args.runs, args.output, device, args.smoke)
    else:
        from .inference import infer

        infer(config, args.run, args.output, device, args.window)


if __name__ == "__main__":
    main()
