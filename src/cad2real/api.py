"""FastAPI application serving the CAD2Real Inspector API and interactive dashboard."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cad2real.config import PipelineConfig
from cad2real.loader import discover_cases, load_case_from_paths
from cad2real.pipeline import run_case_by_id, run_inspection_on_loaded
from cad2real.schemas import CaseInfo, InspectionReport


def create_app(cfg: PipelineConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    config = cfg or PipelineConfig()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="CAD2Real Inspector — VizExperts AI Engineering Suite",
        version="0.1.0",
        description="Production CAD-to-Real assembly part verification & metric digital-twin architecture.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    report_cache: dict[str, InspectionReport] = {}

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "device": config.device}

    @app.get("/api/cases", response_model=list[CaseInfo])
    def list_cases() -> list[CaseInfo]:
        return discover_cases(config.data_dir)

    @app.post("/api/inspect/upload", response_model=InspectionReport)
    async def inspect_upload(
        real_image: UploadFile = File(...),
        cad_image: UploadFile = File(...),
        mask_image: UploadFile = File(...),
        part_map_json: UploadFile = File(...),
    ) -> InspectionReport:
        upload_id = f"custom_{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            real_p = tmp_dir / (real_image.filename or "real.png")
            cad_p = tmp_dir / (cad_image.filename or "cad.png")
            mask_p = tmp_dir / (mask_image.filename or "mask.bmp")
            json_p = tmp_dir / (part_map_json.filename or "parts.json")

            for up, dst in [
                (real_image, real_p),
                (cad_image, cad_p),
                (mask_image, mask_p),
                (part_map_json, json_p),
            ]:
                dst.write_bytes(await up.read())

            try:
                loaded = load_case_from_paths(
                    case_id=upload_id,
                    case_title=f"Custom Upload — {real_image.filename or upload_id}",
                    cad_path=cad_p,
                    real_path=real_p,
                    mask_path=mask_p,
                    json_path=json_p,
                    cfg=config,
                )
                report = run_inspection_on_loaded(loaded, config)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Inspection failed: {exc}") from exc

        report_cache[upload_id] = report
        return report

    @app.post("/api/inspect/{case_id}", response_model=InspectionReport)
    def inspect_case(
        case_id: str,
        force: bool = Query(default=False, description="Bypass cache and re-run inference."),
    ) -> InspectionReport:
        if not force and case_id in report_cache:
            return report_cache[case_id]
        try:
            report = run_case_by_id(case_id, config)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        report_cache[case_id] = report
        return report

    app.mount("/outputs", StaticFiles(directory=str(config.output_dir)), name="outputs")

    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
