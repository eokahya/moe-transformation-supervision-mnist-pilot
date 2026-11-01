"""CLI: technical -> freeze -> scientific -> analyze.

  python -m mts technical  --out technical_outputs/<name>
  python -m mts freeze     --manifest freeze/FREEZE_MANIFEST.json --output-dir results/scientific_v1
  python -m mts scientific --manifest freeze/FREEZE_MANIFEST.json
  python -m mts analyze    --run-dir results/scientific_v1
"""
import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mts")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("technical", help="technical checks, 32-original overfit, benchmark, smoke (no scientific data)")
    t.add_argument("--out", required=True)
    t.add_argument("--skip", nargs="*", default=[], choices=["overfit", "benchmark", "smoke"])
    f = sub.add_parser("freeze", help="hash code/config/protocol/data/split/environment (coordinator only)")
    f.add_argument("--manifest", required=True)
    f.add_argument("--output-dir", required=True, help="scientific output directory (must not exist)")
    s = sub.add_parser("scientific", help="verify freeze, train 18 runs, evaluate pilot once (coordinator only)")
    s.add_argument("--manifest", required=True)
    s.add_argument("--i-am-the-coordinator", action="store_true", required=True,
                   help="explicit acknowledgement that the protocol is frozen and execution is authorised")
    a = sub.add_parser("analyze", help="metrics, bootstrap, decision, plots, Turkish report")
    a.add_argument("--run-dir", required=True)
    args = p.parse_args(argv)

    if args.cmd == "technical":
        from .technical import run_technical
        run_technical(PROJECT_ROOT, os.path.abspath(args.out), skip=tuple(args.skip))
    elif args.cmd == "freeze":
        from .freeze import create_freeze
        m = create_freeze(PROJECT_ROOT, "scientific", os.path.abspath(args.manifest), os.path.abspath(args.output_dir))
        print(f"frozen {len(m['files'])} files; config {m['config_sha256'][:16]}; output {m['output_dir']}")
    elif args.cmd == "scientific":
        from .freeze import verify_freeze
        from .campaign import run_campaign
        manifest = verify_freeze(os.path.abspath(args.manifest), PROJECT_ROOT)
        if manifest["mode"] != "scientific":
            sys.exit("manifest is not a scientific freeze")
        status = run_campaign(manifest, manifest["output_dir"])
        print({k: v["status"] for k, v in status["runs"].items()})
        print(f"training_complete={status['training_complete']} pilot_evaluated={status['pilot_evaluated']}")
    elif args.cmd == "analyze":
        from .analysis import analyze
        res = analyze(args.run_dir)
        print(f"decision: {res['decision']['label']}")


if __name__ == "__main__":
    main()
