import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate and export TRACE family models")
    cmds = parser.add_subparsers(dest="action", required=True)
    prep = cmds.add_parser("prepare", help="Download and verify public benchmark assets")
    prep.add_argument("--data", required=True, type=Path)
    prep.add_argument("--assets", nargs="+", choices=["tsb-m","tsad","metrics","chamber","msds","msds-services","author"],
                      default=["tsad","chamber","msds"])
    export = cmds.add_parser("export", help="Strictly load a trusted checkpoint, then save inference weights only")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--tasks", choices=["tsad", "both"], default="both")
    score = cmds.add_parser("score-tsb", help="CPU-only scoring pass for completed outer-grid predictions")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True, help="Directory containing prediction-manifest.json")
    for name in ("timercd","tsb","rca"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("--checkpoint", type=Path, help="TRACE export or trusted project checkpoint")
        cmd.add_argument("--predictor",choices=["srsa","shifted","severity"] if name=="rca" else ["srsa","shifted","severity","author"],
                         default="srsa")
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cuda")
        if name == "rca":
            cmd.add_argument("--ledger", type=Path, required=True)
            cmd.add_argument("--root-readout", choices=["full", "equal-context", "local-4x8"], default="full",
                             help="TRACE full fault or equal-context windows. local-4x8 is legacy only")
            cmd.add_argument("--threshold", type=float, help="Locked source calibration threshold for alarm-conditioned evaluation")
        else:
            cmd.add_argument("--width", type=int)
            cmd.add_argument("--stride", type=int, default=None)
            cmd.add_argument("--author-query-rows",type=int,default=128,
                             help="Maximum exact query rows per tile on large multivariate original-model inputs")
            cmd.add_argument("--split", choices=["U","M","both"], default="both" if name=="timercd" else None)
            if name == "tsb":
                cmd.add_argument("--predict-only", action="store_true",
                                 help="Save label-free outer-grid scores and stop before invoking score-tsb")
                cmd.add_argument("--outer-grid", choices=["auto", "six", "native", "legacy"], default="auto",
                                 help="MR-TRACE(ZS) uses six scales and defaults to split M. "
                                      "Native and legacy are for earlier architectures.")
            if name == "timercd":
                cmd.add_argument("--metric-engine",choices=["fast","default"],default="fast",
                                 help="Published integration implements both threshold grids; fast is its CLI default")
    industrial = cmds.add_parser("industrial", help="Ingest a release-specific SWaT/WADI or MSDS entity spec")
    industrial.add_argument("--spec", type=Path, required=True)
    industrial.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args,"predictor",None) in {"srsa","shifted"} and args.checkpoint is None:
        parser.error("the SRSA predictor requires --checkpoint")
    if args.action == "export":
        from .inference import export_checkpoint
        export_checkpoint(args.checkpoint, args.output, args.tasks)
    elif args.action == "score-tsb":
        from .tsb_grid import evaluate
        evaluate(args.data, args.output)
    elif args.action == "prepare":
        from .assets import prepare
        prepare(args.data, args.assets)
    elif args.action == "industrial":
        from .adapters import industrial_import
        industrial_import(args.spec, args.data)
    elif args.action == "rca":
        from .rca import run
        run(args)
    else:
        from .tsad import run
        run(args)


if __name__ == "__main__":
    main()
