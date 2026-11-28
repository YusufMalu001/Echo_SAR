"""Typer CLI entrypoint for ECHO-SAR."""

from __future__ import annotations

import typer

from echo_sar_core import __version__

app = typer.Typer(
    name="echo-sar",
    help="ECHO-SAR: Reproducible Sentinel-1 SAR geospatial analytics CLI.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed echo-sar-core version."""
    typer.echo(f"echo-sar {__version__}")


@app.command()
def status() -> None:
    """Report basic CLI readiness."""
    typer.echo("echo-sar-core ready")


if __name__ == "__main__":
    app()
