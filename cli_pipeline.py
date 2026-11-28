"""Entrypoint CLI: descarga de modelo/dataset, validación, inferencia batch y persistencia.

Uso básico:
    python cli_pipeline.py

Opciones adicionales:
    python cli_pipeline.py --force
    python cli_pipeline.py --corte "2016-03-01 18:50"
    python cli_pipeline.py --step-hours 6
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

from src.controllers.cli_controller import CLIController


def build_arg_parser() -> argparse.ArgumentParser:
    """Configura el analizador de argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline CLI para preparar datos, ejecutar pronósticos probabilísticos "
            "con Chronos-Bolt Tiny y persistir artefactos en artifacts/."
        )
    )
    parser.add_argument(
        "--corte",
        type=str,
        default=None,
        help=(
            "Timestamp de un corte específico a agregar/actualizar en caché "
            "(formato 'YYYY-MM-DD HH:MM', p. ej. '2016-03-01 18:50')."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la redescarga del dataset y regeneración completa de artifacts/.",
    )
    parser.add_argument(
        "--step-hours",
        type=int,
        default=6,
        help="Intervalo en horas entre cortes exploratorios generados en caché (default: 6).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Punto de entrada principal de la fase CLI."""
    parser: argparse.ArgumentParser = build_arg_parser()
    args: argparse.Namespace = parser.parse_args(argv)

    project_root: Path = Path(__file__).resolve().parent
    controller: CLIController = CLIController(project_root=project_root)

    try:
        if args.corte:
            result = controller.add_single_cut(cut_str=args.corte, force=bool(args.force))
            return 0 if result is not None else 2
        controller.run_full_pipeline(
            force=bool(args.force),
            step_hours=max(1, int(args.step_hours)),
        )
        return 0
    except Exception as exc:
        controller.view.show_error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
