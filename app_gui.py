"""Entrypoint GUI: interfaz gráfica modular Tkinter + Matplotlib sobre artifacts/.

Valida al arrancar la existencia de `artifacts/historico_procesado.csv` y
`artifacts/resultados_cache.json`. Si faltan, muestra un cuadro de diálogo
indicando que debe ejecutarse primero `python cli_pipeline.py`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox

from src.controllers.gui_controller import GUIController
from src.views.main_window import MainWindow


def main() -> int:
    """Punto de entrada principal de la interfaz gráfica."""
    project_root: Path = Path(__file__).resolve().parent
    controller: GUIController = GUIController(project_root=project_root)

    artifacts_ok, message = controller.validate_artifacts()
    if not artifacts_ok:
        hidden_root = tk.Tk()
        hidden_root.withdraw()
        messagebox.showerror("Artefactos faltantes — Ejecute el CLI primero", message)
        hidden_root.destroy()
        return 1

    try:
        controller.load_artifacts()
    except Exception as exc:
        hidden_root = tk.Tk()
        hidden_root.withdraw()
        messagebox.showerror(
            "Error al cargar artefactos",
            f"Ocurrió un problema al leer los artefactos en 'artifacts/':\n{exc}\n\n"
            "Intente regenerarlos ejecutando: python cli_pipeline.py --force",
        )
        hidden_root.destroy()
        return 1

    app: MainWindow = MainWindow(controller=controller)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
