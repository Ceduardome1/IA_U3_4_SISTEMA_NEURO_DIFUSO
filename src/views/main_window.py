"""Ventana principal (Tk) de navegación modular para la fase GUI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, Optional

from src.controllers.gui_controller import GUIController
from src.views.controlled_window import ControlledWindow
from src.views.explorer_window import ExplorerWindow
from src.views.historical_window import HistoricalWindow


class MainWindow(tk.Tk):
    """Menú principal que despacha las ventanas Toplevel independientes del sistema."""

    def __init__(self, controller: GUIController) -> None:
        super().__init__()
        self.controller: GUIController = controller

        self.title("Diagnóstico de Consumo Eléctrico Residencial — Sugeno + Chronos-Bolt Tiny")
        self.geometry("760x540")
        self.minsize(700, 500)
        self.configure(bg="#F4F6F9")

        self._explorer_win: Optional[ExplorerWindow] = None
        self._historical_win: Optional[HistoricalWindow] = None
        self._controlled_win: Optional[ControlledWindow] = None

        self._configure_styles()
        self._build_layout()

    def _configure_styles(self) -> None:
        """Configura estilos visuales limpios con ttk."""
        style = ttk.Style(self)
        available = style.theme_names()
        if "clam" in available:
            style.theme_use("clam")
        style.configure("Nav.TButton", font=("TkDefaultFont", 10, "bold"), padding=(12, 10))

    def _build_layout(self) -> None:
        """Construye el encabezado, las 3 tarjetas de módulos y la barra de estado."""
        meta: Dict[str, Any] = self.controller.get_metadata()
        val: Dict[str, Any] = self.controller.get_validation_report()

        # --- Encabezado institucional ---
        header = tk.Frame(self, bg="#1E3A5F", padx=20, pady=16)
        header.pack(fill="x")

        tk.Label(
            header,
            text="Diagnóstico del Consumo Eléctrico Residencial",
            font=("TkDefaultFont", 15, "bold"),
            fg="#FFFFFF",
            bg="#1E3A5F",
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            header,
            text=(
                "Pronóstico Probabilístico (Chronos-Bolt Tiny)  •  "
                "Inferencia Difusa Sugeno Orden Cero  •  Recomendaciones CFE"
            ),
            font=("TkDefaultFont", 9),
            fg="#CBD5E1",
            bg="#1E3A5F",
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        tk.Label(
            header,
            text="Tecnológico Nacional de México — Campus Culiacán (Inteligencia Artificial)",
            font=("TkDefaultFont", 8, "italic"),
            fg="#94A3B8",
            bg="#1E3A5F",
            anchor="w",
        ).pack(fill="x", pady=(2, 0))

        # --- Cuerpo: tarjetas de navegación modular ---
        body = ttk.Frame(self, padding=(20, 16))
        body.pack(fill="both", expand=True)

        ttk.Label(
            body,
            text="Seleccione el módulo de consulta y análisis:",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        self._add_module_card(
            parent=body,
            title="1. Explorador Temporal, Hechos CFE y Gráfica Sugeno",
            description=(
                "Consulte cualquiera de los cortes temporales en caché, ingrese hechos observables "
                "del hogar (Sí / No / Desconocido), visualice en tiempo real las funciones de "
                "pertenencia con activaciones μ y revise la traza completa Sugeno + CFE."
            ),
            button_text="Abrir Explorador",
            command=self.open_explorer_window,
        )

        self._add_module_card(
            parent=body,
            title="2. Pruebas Históricas Obligatorias (H1–H3) vs Persistencia",
            description=(
                "Revise los cortes históricos de mañana (H1), mediodía (H2) y tarde (H3), "
                "comparando la banda [P10, P50, P90], referencia de 14 días, lectura real y "
                "error absoluto de Chronos-Bolt Tiny contra la línea base de persistencia."
            ),
            button_text="Abrir Pruebas H1–H3",
            command=self.open_historical_window,
        )

        self._add_module_card(
            parent=body,
            title="3. Pruebas Controladas (C1–C5) y Caso de Traslape Manual (C6)",
            description=(
                "Ejecute y audite los casos de verificación C1–C6 de la ERS: comparativa explícita "
                "C2 vs C4 (dato desconocido), manejo de referencia nula en C5 y desglose paso a paso "
                "del traslape de 4 reglas en C6 (Prioridad = 28.00)."
            ),
            button_text="Abrir Pruebas C1–C6",
            command=self.open_controlled_window,
        )

        # --- Barra de estado inferior con información de artefactos ---
        status_frame = ttk.Frame(self, padding=(16, 8))
        status_frame.pack(fill="x", side="bottom")
        ttk.Separator(status_frame, orient="horizontal").pack(fill="x", pady=(0, 6))

        total_cuts: int = int(meta.get("total_cortes_exploratorios", 0))
        registros: int = int(val.get("registros_validos", 0))
        fecha_ini: str = str(val.get("fecha_inicio", "--"))[:10]
        fecha_fin: str = str(val.get("fecha_fin", "--"))[:10]
        gen_en: str = str(meta.get("generado_en", "--"))

        status_text: str = (
            f"Artefactos cargados (offline)  |  Registros válidos: {registros:,} "
            f"({fecha_ini} a {fecha_fin})  |  Cortes en caché: {total_cuts}  |  Generado: {gen_en}"
        )
        ttk.Label(status_frame, text=status_text, font=("TkDefaultFont", 8)).pack(anchor="w")

    @staticmethod
    def _add_module_card(
        parent: ttk.Frame,
        title: str,
        description: str,
        button_text: str,
        command: Callable[[], None],
    ) -> None:
        """Agrega una tarjeta de módulo con título, descripción y botón de apertura."""
        card = ttk.LabelFrame(parent, text=title, padding=(12, 8))
        card.pack(fill="x", pady=6)
        card.columnconfigure(0, weight=1)
        card.columnconfigure(1, weight=0)

        ttk.Label(
            card,
            text=description,
            wraplength=500,
            justify="left",
            font=("TkDefaultFont", 9),
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))

        ttk.Button(
            card,
            text=button_text,
            style="Nav.TButton",
            command=command,
            width=20,
        ).grid(row=0, column=1, sticky="e")

    def open_explorer_window(self) -> None:
        """Abre o enfoca la Ventana 1 (Explorador temporal + CFE + Gráfica Sugeno)."""
        if self._explorer_win is not None and self._explorer_win.winfo_exists():
            self._explorer_win.deiconify()
            self._explorer_win.lift()
            self._explorer_win.focus_force()
            return
        self._explorer_win = ExplorerWindow(self, self.controller)

    def open_historical_window(self) -> None:
        """Abre o enfoca la Ventana 2 (Pruebas Históricas H1–H3)."""
        if self._historical_win is not None and self._historical_win.winfo_exists():
            self._historical_win.deiconify()
            self._historical_win.lift()
            self._historical_win.focus_force()
            return
        self._historical_win = HistoricalWindow(self, self.controller)

    def open_controlled_window(self) -> None:
        """Abre o enfoca la Ventana 3 (Pruebas Controladas C1–C6)."""
        if self._controlled_win is not None and self._controlled_win.winfo_exists():
            self._controlled_win.deiconify()
            self._controlled_win.lift()
            self._controlled_win.focus_force()
            return
        self._controlled_win = ControlledWindow(self, self.controller)
