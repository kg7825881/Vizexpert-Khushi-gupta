"""Command-line interface for batch CAD2Real inspection and report export."""

from __future__ import annotations

import argparse
from pathlib import Path

from cad2real.config import PipelineConfig
from cad2real.loader import discover_cases, load_case_from_paths
from cad2real.pipeline import run_case_by_id, run_inspection_on_loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD2Real Inspector CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("inspect", help="Run inspection on built-in cases or custom files.")
    p_run.add_argument("--case", type=str, help="Built-in case_id to run.")
    p_run.add_argument("--all", action="store_true", help="Run all built-in cases.")
    p_run.add_argument("--real", type=Path, help="Path to Real image.")
    p_run.add_argument("--cad", type=Path, help="Path to CAD image.")
    p_run.add_argument("--mask", type=Path, help="Path to Mask image.")
    p_run.add_argument("--json", type=Path, help="Path to PartNamesToPixelMap JSON.")
    p_run.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory.")

    args = parser.parse_args()
    cfg = PipelineConfig(output_dir=args.out)

    if args.command == "inspect":
        if args.all:
            for c in discover_cases(cfg.data_dir):
                rep = run_case_by_id(c.case_id, cfg)
                (cfg.output_dir / rep.case_id / "report.json").write_text(
                    rep.model_dump_json(indent=2), encoding="utf-8"
                )
                print(
                    f"[{rep.case_id}] {rep.summary.present_count}/{rep.summary.inspectable_parts} present "
                    f"({rep.summary.completeness_pct}%) -> {rep.artifacts['composite']}"
                )
        elif args.case:
            rep = run_case_by_id(args.case, cfg)
            (cfg.output_dir / rep.case_id / "report.json").write_text(
                rep.model_dump_json(indent=2), encoding="utf-8"
            )
            print(rep.model_dump_json(indent=2))
        elif args.real and args.cad and args.mask and args.json:
            loaded = load_case_from_paths(
                case_id="cli_custom",
                case_title=f"CLI Inspection — {args.real.name}",
                cad_path=args.cad,
                real_path=args.real,
                mask_path=args.mask,
                json_path=args.json,
                cfg=cfg,
            )
            rep = run_inspection_on_loaded(loaded, cfg)
            (cfg.output_dir / rep.case_id / "report.json").write_text(
                rep.model_dump_json(indent=2), encoding="utf-8"
            )
            print(rep.model_dump_json(indent=2))
        else:
            parser.error("Specify --all, --case <id>, or all four --real --cad --mask --json paths.")


if __name__ == "__main__":
    main()
