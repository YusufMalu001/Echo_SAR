"""Typer CLI entrypoint for ECHO-SAR."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml

from echo_sar_core import __version__
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod
from echo_sar_core.detect.runner import run_detector, sweep_detectors
from echo_sar_core.errors import EchoSarError
from echo_sar_core.ingest.catalog import search_scenes
from echo_sar_core.ingest.downloader import download_file, estimate_download_size
from echo_sar_core.ingest.manifest import create_manifest, load_manifest, verify_manifest_files
from echo_sar_core.ingest.sen1floods11 import generate_synthetic_chip
from echo_sar_core.ingest.validators import validate_raster_tile
from echo_sar_core.preprocess import (
    FromScratchNumpyPreprocessor,
    HyP3RTCPreprocessor,
    Preprocessor,
    SNAPGPTPreprocessor,
)
from echo_sar_core.qa import compare_backends_e3b, generate_scene_qc_report
from echo_sar_core.schemas import SceneMetadata, SceneQuery
from echo_sar_core.speckle import SpeckleMethod

app = typer.Typer(
    name="echo-sar",
    help="ECHO-SAR: Reproducible Sentinel-1 SAR geospatial analytics CLI.",
    no_args_is_help=True,
)
ingest_app = typer.Typer(help="Ingest, validate, and manifest Sentinel-1 & benchmark data.")
preprocess_app = typer.Typer(help="Calibrate, speckle-filter, QC, and compare SAR backends.")
analyze_app = typer.Typer(help="Run statistical signal analysis and experiment reports.")
detect_app = typer.Typer(help="Run flood/change detection algorithms and parameter sweeps.")
validate_app = typer.Typer(help="Run M5 validation suite, LOEO, and Parquet results.")
research_app = typer.Typer(help="Run M6 differentiating research experiments.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(preprocess_app, name="preprocess")
app.add_typer(analyze_app, name="analyze")
app.add_typer(detect_app, name="detect")
app.add_typer(validate_app, name="validate")
app.add_typer(research_app, name="research")


@app.command()
def version() -> None:
    """Print the installed echo-sar-core version."""
    typer.echo(f"echo-sar {__version__}")


@app.command()
def status() -> None:
    """Report basic CLI readiness."""
    typer.echo("echo-sar-core ready")


@ingest_app.command("search")
def ingest_search(
    bbox: Annotated[str, typer.Option(help="Comma-separated minx,miny,maxx,maxy in WGS84.")],
    start: Annotated[str, typer.Option(help="ISO start date/datetime.")],
    end: Annotated[str, typer.Option(help="ISO end date/datetime.")],
    provider: Annotated[Literal["cdse", "asf"], typer.Option(help="Catalog provider.")] = "cdse",
    orbit_direction: Annotated[Literal["ASCENDING", "DESCENDING"] | None, typer.Option()] = None,
    relative_orbit: Annotated[int | None, typer.Option()] = None,
    product_type: Annotated[Literal["GRD", "SLC"], typer.Option()] = "GRD",
    max_results: Annotated[int, typer.Option(min=1, max=200)] = 5,
    offline_fixture: Annotated[Path | None, typer.Option(help="Cached JSON fixture path.")] = None,
    out: Annotated[Path | None, typer.Option(help="Optional JSON output path.")] = None,
) -> None:
    """Search Sentinel-1 scenes from CDSE STAC, ASF, or an offline fixture."""
    parts = [float(x.strip()) for x in bbox.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("bbox must have 4 comma-separated floats: minx,miny,maxx,maxy")
    query = SceneQuery(
        bbox_wgs84=(parts[0], parts[1], parts[2], parts[3]),
        start_date=datetime.fromisoformat(start.replace("Z", "+00:00")),
        end_date=datetime.fromisoformat(end.replace("Z", "+00:00")),
        orbit_direction=orbit_direction,
        relative_orbit=relative_orbit,
        product_type=product_type,
        max_results=max_results,
    )
    try:
        results = search_scenes(query, provider=provider, offline_fixture=offline_fixture)
    except EchoSarError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    payload = [s.model_dump(mode="json") for s in results]
    text = json.dumps(payload, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    typer.echo(f"Found {len(results)} scenes.")
    if out is None:
        typer.echo(text)


@ingest_app.command("download")
def ingest_download(
    url: Annotated[str, typer.Option(help="URL to download.")],
    dest: Annotated[Path, typer.Option(help="Destination file path.")],
    expected_sha256: Annotated[str | None, typer.Option()] = None,
    dry_run: Annotated[bool, typer.Option(help="Estimate size only without downloading.")] = False,
    size_bytes: Annotated[int | None, typer.Option(help="Known byte size for dry-run.")] = None,
) -> None:
    """Download a file with resume & checksum verification, or run a size-estimate dry run."""
    if dry_run:
        dummy = SceneMetadata(
            scene_id=dest.stem,
            provider="cdse_stac",
            acquisition_time=datetime.now(),
            bbox_wgs84=(-180.0, -90.0, 180.0, 90.0),
            size_bytes=size_bytes,
            download_url=url,
        )
        typer.echo(json.dumps(estimate_download_size([dummy]), indent=2))
        return

    try:
        out_path = download_file(url, dest, expected_sha256=expected_sha256)
    except EchoSarError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Downloaded: {out_path}")


@ingest_app.command("validate")
def ingest_validate(
    path: Annotated[Path, typer.Argument(help="GeoTIFF tile path or manifest JSON path.")],
    max_nodata_ratio: Annotated[float, typer.Option()] = 0.5,
    expected_crs: Annotated[str | None, typer.Option()] = None,
    require_vh: Annotated[bool, typer.Option()] = False,
    base_dir: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Validate a raster tile or verify all files in a manifest JSON."""
    try:
        if path.suffix.lower() == ".json":
            manifest = load_manifest(path)
            count = verify_manifest_files(manifest, base_dir=base_dir)
            typer.echo(f"Manifest OK: {count} assets verified for {manifest.event_name}.")
        else:
            req_pols = ("VH",) if require_vh else ()
            info = validate_raster_tile(
                path,
                max_nodata_ratio=max_nodata_ratio,
                expected_crs=expected_crs,
                required_polarizations=req_pols,
            )
            typer.echo(json.dumps(info, indent=2))
    except EchoSarError as exc:
        typer.echo(f"VALIDATION FAILED: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@ingest_app.command("manifest")
def ingest_manifest(
    event_name: Annotated[str, typer.Option(help="Event identifier (e.g., Ghana_demo).")],
    out_path: Annotated[Path, typer.Option(help="Output manifest JSON path.")],
    data_dir: Annotated[Path, typer.Option(help="Root data directory for cached files.")] = Path(
        "data"
    ),
    sen1floods11_chip: Annotated[
        str | None,
        typer.Option(help="Optional Sen1Floods11 chip prefix (e.g., Ghana_103272) to fetch/cache."),
    ] = None,
    synthetic_fallback: Annotated[bool, typer.Option(help="Generate synthetic chip.")] = False,
) -> None:
    """Ingest demo chip(s) and write a reproducible event manifest."""
    event_dir = data_dir / "raw" / event_name
    event_dir.mkdir(parents=True, exist_ok=True)
    asset_specs: list[tuple[str, str, str, Path]] = []
    used_synthetic = False

    if sen1floods11_chip is not None:
        base_url = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled"
        s1_name = f"{sen1floods11_chip}_S1Hand.tif"
        lbl_name = f"{sen1floods11_chip}_LabelHand.tif"
        s1_dest = event_dir / s1_name
        lbl_dest = event_dir / lbl_name

        if synthetic_fallback:
            parts = sen1floods11_chip.split("_", 1)
            generate_synthetic_chip(
                event_dir,
                event=parts[0],
                chip_id=parts[1] if len(parts) > 1 else "000001",
            )
            used_synthetic = True
            s1_url = "synthetic://local"
            lbl_url = "synthetic://local"
        else:
            s1_url = f"{base_url}/S1Hand/{s1_name}"
            lbl_url = f"{base_url}/LabelHand/{lbl_name}"
            if not s1_dest.exists():
                download_file(s1_url, s1_dest)
            if not lbl_dest.exists():
                download_file(lbl_url, lbl_dest)

        validate_raster_tile(s1_dest, expected_crs="EPSG:4326", required_polarizations=("VV", "VH"))
        validate_raster_tile(lbl_dest, expected_crs="EPSG:4326")
        asset_specs.append((sen1floods11_chip, "s1_hand", s1_url, s1_dest))
        asset_specs.append((sen1floods11_chip, "label_hand", lbl_url, lbl_dest))

    manifest = create_manifest(
        event_name=event_name,
        out_path=out_path,
        asset_specs=asset_specs,
        base_dir=data_dir,
        synthetic_fallback=used_synthetic,
    )
    typer.echo(f"Wrote manifest {out_path} ({len(manifest.assets)} assets).")


@preprocess_app.command("run")
def preprocess_run(
    input_path: Annotated[Path, typer.Argument(help="Input calibrated S1 GeoTIFF or granule.")],
    output_dir: Annotated[Path, typer.Option(help="Output directory for ProcessedScene COG.")],
    backend: Annotated[Literal["numpy", "hyp3", "snap"], typer.Option()] = "numpy",
    speckle_filter: Annotated[SpeckleMethod, typer.Option()] = "refined_lee",
    window_size: Annotated[int, typer.Option(min=3, max=15)] = 5,
) -> None:
    """Run SAR preprocessing backend and emit a ProcessedScene JSON + COG."""
    proc: Preprocessor
    if backend == "numpy":
        proc = FromScratchNumpyPreprocessor()
    elif backend == "hyp3":
        proc = HyP3RTCPreprocessor()
    else:
        proc = SNAPGPTPreprocessor()

    try:
        scene = proc.process(
            input_path,
            output_dir,
            speckle_filter=speckle_filter,
            window_size=window_size,
        )
    except EchoSarError as exc:
        typer.echo(f"PREPROCESS SKIPPED/FAILED: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    meta_path = output_dir / f"{input_path.stem}_processed_{proc.backend_name}.json"
    meta_path.write_text(scene.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Processed {scene.cog_path} (ENL={scene.enl_estimate})")


@preprocess_app.command("qc")
def preprocess_qc(
    processed_cog: Annotated[Path, typer.Argument(help="ProcessedScene 6-band COG path.")],
    out_dir: Annotated[Path, typer.Option(help="Directory for QC JSON and PNG.")],
    raw_s1_path: Annotated[Path | None, typer.Option(help="Optional raw S1 GeoTIFF.")] = None,
) -> None:
    """Generate per-scene QC report (JSON + PNG)."""
    json_path, png_path = generate_scene_qc_report(processed_cog, out_dir, raw_s1_path=raw_s1_path)
    typer.echo(f"QC written: {json_path}, {png_path}")


@preprocess_app.command("compare-backends")
def preprocess_compare_backends(
    cog_a: Annotated[Path, typer.Argument(help="First processed COG.")],
    cog_b: Annotated[Path, typer.Argument(help="Second processed COG.")],
    out_json: Annotated[Path, typer.Option(help="Output E3b comparison JSON.")],
    label_a: Annotated[str, typer.Option()] = "backend_a",
    label_b: Annotated[str, typer.Option()] = "backend_b",
) -> None:
    """Run E3b backend parity comparison (pixel diff, correlation, JS divergence)."""
    report = compare_backends_e3b(cog_a, cog_b, out_json, label_a=label_a, label_b=label_b)
    typer.echo(json.dumps(report, indent=2))


@analyze_app.command("stats")
def analyze_stats(
    event: Annotated[str, typer.Option(help="Event name matching manifests/<event>.json.")],
    manifests_dir: Annotated[Path, typer.Option()] = Path("manifests"),
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    out_md: Annotated[Path, typer.Option()] = Path("docs/results/M3_stats.md"),
    figures_dir: Annotated[Path, typer.Option()] = Path("docs/results/figures"),
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Run M3 signal statistics and generate docs/results/M3_stats.md with figures."""
    from echo_sar_analysis.stats.report import generate_m3_stats_report

    summary = generate_m3_stats_report(
        event,
        manifest_path=manifests_dir / f"{event}.json",
        data_dir=data_dir,
        out_md=out_md,
        figures_dir=figures_dir,
        seed=seed,
    )
    typer.echo(json.dumps(summary, indent=2))


@detect_app.command("run")
def detect_run(
    post_path: Annotated[Path, typer.Argument(help="Post-event S1 or ProcessedScene COG.")],
    out_dir: Annotated[Path, typer.Option(help="Output directory for ChangeResult & COGs.")],
    method: Annotated[DetectorMethod, typer.Option()] = "hsba",
    pre_path: Annotated[Path | None, typer.Option(help="Optional pre-event S1/COG.")] = None,
    config_file: Annotated[Path | None, typer.Option("--config", help="YAML config.")] = None,
) -> None:
    """Run a single ChangeDetector and emit ChangeResult JSON + COGs."""
    if config_file is not None:
        raw_cfg = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        cfg = DetectorConfig(**raw_cfg)
    else:
        cfg = DetectorConfig(method=method)

    res = run_detector(cfg, post_path, out_dir, pre_path=pre_path)
    typer.echo(res.model_dump_json(indent=2))


@detect_app.command("sweep")
def detect_sweep(
    post_path: Annotated[Path, typer.Argument(help="Post-event S1 or ProcessedScene COG.")],
    out_dir: Annotated[Path, typer.Option(help="Output directory for sweep results.")],
    methods: Annotated[
        str,
        typer.Option(
            help="Comma-separated methods (defaults to all 8+ single/bi-temporal methods)."
        ),
    ] = (
        "static_db,otsu,kittler_illingworth,hsba,dist_fit,"
        "log_ratio_otsu,log_ratio_ki,gamma_glrt_cfar,gmm_mrf"
    ),
    pre_path: Annotated[Path | None, typer.Option(help="Optional pre-event S1/COG.")] = None,
    label_path: Annotated[Path | None, typer.Option(help="Optional LabelHand GeoTIFF.")] = None,
) -> None:
    """Run a sweep of ChangeDetectors and generate comparison summary + PNG."""
    method_list = [m.strip() for m in methods.split(",") if m.strip()]
    configs = [DetectorConfig(method=m) for m in method_list]  # type: ignore[arg-type]
    results, fig = sweep_detectors(
        configs, post_path, out_dir, pre_path=pre_path, label_path=label_path
    )
    typer.echo(f"Swept {len(results)} methods. Figure: {fig}")


@validate_app.command("run")
def validate_run(
    out_parquet: Annotated[Path, typer.Option()] = Path("docs/results/m5_results.parquet"),
    out_md: Annotated[Path, typer.Option()] = Path("docs/results/M5_RESULTS.md"),
    figures_dir: Annotated[Path, typer.Option()] = Path("docs/results/figures"),
    held_out: Annotated[str, typer.Option()] = "Bolivia_demo",
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Run M5 validation suite (E1/E2/E4/E5/E6 + LOEO) on ingested demo events."""
    from echo_sar_analysis.validation.runner import load_demo_event_samples, run_m5_suite

    samples = load_demo_event_samples(seed=seed)
    summary = run_m5_suite(
        samples,
        out_parquet=out_parquet,
        out_md=out_md,
        figures_dir=figures_dir,
        held_out_event=held_out,
        seed=seed,
    )
    typer.echo(json.dumps(summary, indent=2, default=str))


@research_app.command("run")
def research_run(
    config: Annotated[Path, typer.Option("--config", help="YAML config path.")] = Path(
        "configs/m6_research.yaml"
    ),
) -> None:
    """Run M6 differentiating research suite from a YAML config."""
    from echo_sar_analysis.m6.runner import run_m6_suite

    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    run_m6_suite(
        out_md=Path(raw.get("out_md", "docs/results/M6_RESULTS.md")),
        out_json=Path(raw.get("out_json", "docs/results/m6_summary.json")),
        figures_dir=Path(raw.get("figures_dir", "docs/results/figures")),
        held_out_event=str(raw.get("held_out_event", "Bolivia_demo")),
        unet_epochs=int(raw.get("unet_epochs", 12)),
        conformal_alpha=float(raw.get("conformal_alpha", 0.10)),
        seed=int(raw.get("seed", 42)),
    )
    typer.echo(f"M6 suite complete: {raw.get('out_md', 'docs/results/M6_RESULTS.md')}")


if __name__ == "__main__":
    app()
