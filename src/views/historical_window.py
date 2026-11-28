"""Ventana 2 (Toplevel): Resultados históricos H1–H3 y comparativa vs persistencia."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional

from matplotlib.axes import Axes
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from src.controllers.gui_controller import GUIController


class HistoricalWindow(tk.Toplevel):
    """Ventana modular que presenta las pruebas históricas obligatorias H1–H3."""

    def __init__(self, master: tk.Misc, controller: GUIController) -> None:
        super().__init__(master)
        self.controller: GUIController = controller
        self.records: List[Dict[str, Any]] = self.controller.get_historical_cases()

        self.title("Pruebas Históricas Obligatorias (H1–H3) vs Línea Base de Persistencia")
        self.geometry("1220x780")
        self.minsize(1040, 680)
        self.configure(bg="#F4F6F9")

        self.tree: Optional[ttk.Treeview] = None
        self.txt_notes: Optional[tk.Text] = None
        self.fig: Figure = Figure(figsize=(10.5, 3.6), dpi=100)
        self.ax_forecast: Axes
        self.ax_errors: Axes
        self.ax_forecast, self.ax_errors = self.fig.subplots(1, 2)
        self.canvas: Optional[FigureCanvasTkAgg] = None

        self._build_layout()
        self._populate_table()
        self._render_charts()
        self._render_notes()

    def _build_layout(self) -> None:
        """Construye la tabla H1–H3, las gráficas comparativas y el panel de notas."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(2, weight=0)

        # --- Tabla superior H1–H3 ---
        table_frame = ttk.LabelFrame(
            self,
            text="Resultados Cuantitativos de Pruebas Históricas (Partición train — Chronos-Bolt Tiny)",
            padding=8,
        )
        table_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        table_frame.columnconfigure(0, weight=1)

        columns = (
            "caso",
            "corte",
            "objetivo",
            "p10",
            "p50",
            "p90",
            "ref",
            "real",
            "ae_ch",
            "ae_bs",
            "exceso",
            "amplitud",
            "prioridad",
            "categoria",
        )
        headings = {
            "caso": "Caso",
            "corte": "Corte (t)",
            "objetivo": "Objetivo (t+10m)",
            "p10": "P10",
            "p50": "P50",
            "p90": "P90",
            "ref": "Ref 14d",
            "real": "Real",
            "ae_ch": "AE Chronos",
            "ae_bs": "AE Base",
            "exceso": "Exceso %",
            "amplitud": "Amplitud %",
            "prioridad": "Prioridad",
            "categoria": "Categoría",
        }
        widths = {
            "caso": 115,
            "corte": 122,
            "objetivo": 122,
            "p10": 62,
            "p50": 62,
            "p90": 62,
            "ref": 68,
            "real": 62,
            "ae_ch": 80,
            "ae_bs": 72,
            "exceso": 74,
            "amplitud": 80,
            "prioridad": 72,
            "categoria": 74,
        }

        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=4)
        for col in columns:
            self.tree.heading(col, text=headings[col])
            anchor = "w" if col in {"caso", "corte", "objetivo"} else "center"
            self.tree.column(col, width=widths[col], anchor=anchor)
        self.tree.grid(row=0, column=0, sticky="ew")

        # --- Gráficas comparativas ---
        chart_frame = ttk.LabelFrame(
            self,
            text="Comparativa Visual: Banda Predictiva [P10, P50, P90] vs Real y Errores Absolutos",
            padding=6,
        )
        chart_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(0, weight=1)

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # --- Panel inferior: Notas de desplazamiento y traza resumen ---
        notes_frame = ttk.LabelFrame(
            self,
            text="Evaluación Post-Diagnóstico, Reglas Activadas y Notas de Continuidad",
            padding=8,
        )
        notes_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))
        notes_frame.columnconfigure(0, weight=1)

        self.txt_notes = tk.Text(
            notes_frame,
            height=9,
            wrap="word",
            font=("Consolas", 9),
            bg="#FFFFFF",
            relief="flat",
            padx=8,
            pady=6,
        )
        scroll = ttk.Scrollbar(notes_frame, orient="vertical", command=self.txt_notes.yview)
        self.txt_notes.configure(yscrollcommand=scroll.set, state="disabled")
        self.txt_notes.grid(row=0, column=0, sticky="ew")
        scroll.grid(row=0, column=1, sticky="ns")

    def _populate_table(self) -> None:
        """Llena la tabla Treeview con los registros H1–H3."""
        if self.tree is None:
            return
        for item in self.tree.get_children():
            self.tree.delete(item)

        for rec in self.records:
            sug: Dict[str, Any] = rec["sugeno"]
            ex_txt: str = f"{sug['exceso_pct']:.1f}%" if sug.get("exceso_pct") is not None else "N/A"
            amp_txt: str = (
                f"{sug['amplitud_pct']:.1f}%" if sug.get("amplitud_pct") is not None else "N/A"
            )
            prio_txt: str = f"{sug['prioridad']:.2f}" if sug.get("prioridad") is not None else "N/A"
            cat_txt: str = str(sug.get("categoria", "N/A"))

            self.tree.insert(
                "",
                "end",
                values=(
                    rec["etiqueta"],
                    str(rec["corte_usado"])[:16],
                    str(rec["objetivo_timestamp"])[:16],
                    f"{rec['p10']:.1f}",
                    f"{rec['p50']:.1f}",
                    f"{rec['p90']:.1f}",
                    f"{rec['referencia']:.1f}",
                    f"{rec['lectura_real_objetivo']:.1f}",
                    f"{rec['ae_chronos']:.2f}",
                    f"{rec['ae_base']:.2f}",
                    ex_txt,
                    amp_txt,
                    prio_txt,
                    cat_txt,
                ),
            )

    def _render_charts(self) -> None:
        """Renderiza la comparativa de cuantiles vs real y AE Chronos vs AE Persistencia."""
        self.ax_forecast.clear()
        self.ax_errors.clear()

        if not self.records:
            return

        labels: List[str] = [str(r["etiqueta"]) for r in self.records]
        x_pos: np.ndarray = np.arange(len(labels), dtype=np.float64)

        p10s: np.ndarray = np.array([float(r["p10"]) for r in self.records])
        p50s: np.ndarray = np.array([float(r["p50"]) for r in self.records])
        p90s: np.ndarray = np.array([float(r["p90"]) for r in self.records])
        refs: np.ndarray = np.array([float(r["referencia"]) for r in self.records])
        reals: np.ndarray = np.array([float(r["lectura_real_objetivo"]) for r in self.records])

        yerr_low: np.ndarray = np.maximum(0.0, p50s - p10s)
        yerr_high: np.ndarray = np.maximum(0.0, p90s - p50s)

        # Subgráfica 1: P50 + banda [P10, P90], Referencia 14d y Real
        self.ax_forecast.errorbar(
            x_pos - 0.16,
            p50s,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            color="#1D4ED8",
            ecolor="#60A5FA",
            elinewidth=3.0,
            capsize=6,
            markersize=7,
            label="Chronos P50 [P10–P90]",
        )
        self.ax_forecast.scatter(
            x_pos + 0.04,
            refs,
            marker="s",
            s=65,
            color="#D97706",
            label="Consumo habitual (Ref 14d)",
            zorder=4,
        )
        self.ax_forecast.scatter(
            x_pos + 0.22,
            reals,
            marker="^",
            s=75,
            color="#16A34A",
            label="Lectura real (t+10m)",
            zorder=5,
        )

        self.ax_forecast.set_title("Pronóstico Probabilístico vs Referencia y Real (Wh)", fontsize=10, fontweight="bold")
        self.ax_forecast.set_xticks(x_pos)
        self.ax_forecast.set_xticklabels(labels)
        self.ax_forecast.set_ylabel("Consumo eléctrico (Wh)")
        self.ax_forecast.grid(True, axis="y", linestyle=":", alpha=0.5)
        self.ax_forecast.legend(loc="upper left", fontsize=8)

        # Subgráfica 2: AE Chronos vs AE Base (Persistencia)
        ae_ch: np.ndarray = np.array([float(r["ae_chronos"]) for r in self.records])
        ae_bs: np.ndarray = np.array([float(r["ae_base"]) for r in self.records])
        bar_w: float = 0.34

        bars_ch = self.ax_errors.bar(
            x_pos - bar_w / 2,
            ae_ch,
            width=bar_w,
            color="#2563EB",
            label="AE Chronos |P50 - y_real|",
        )
        bars_bs = self.ax_errors.bar(
            x_pos + bar_w / 2,
            ae_bs,
            width=bar_w,
            color="#9CA3AF",
            label="AE Persistencia |y_t - y_real|",
        )

        for bar in list(bars_ch) + list(bars_bs):
            h: float = float(bar.get_height())
            self.ax_errors.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

        self.ax_errors.set_title("Error Absoluto: Chronos-Bolt Tiny vs Persistencia (Wh)", fontsize=10, fontweight="bold")
        self.ax_errors.set_xticks(x_pos)
        self.ax_errors.set_xticklabels(labels)
        self.ax_errors.set_ylabel("Error absoluto (Wh)")
        self.ax_errors.set_ylim(0, max(float(np.max(np.concatenate([ae_ch, ae_bs]))) * 1.22, 10.0))
        self.ax_errors.grid(True, axis="y", linestyle=":", alpha=0.5)
        self.ax_errors.legend(loc="upper right", fontsize=8)

        self.fig.tight_layout()
        if self.canvas is not None:
            self.canvas.draw()

    def _render_notes(self) -> None:
        """Muestra resumen de MAE promedio, reglas Sugeno activadas y notas de desplazamiento."""
        if self.txt_notes is None:
            return
        lines: List[str] = []

        if self.records:
            mae_ch: float = float(np.mean([float(r["ae_chronos"]) for r in self.records]))
            mae_bs: float = float(np.mean([float(r["ae_base"]) for r in self.records]))
            lines.append(
                f"RESUMEN AGREGADO H1–H3:  MAE Chronos = {mae_ch:.2f} Wh  |  "
                f"MAE Persistencia (Base) = {mae_bs:.2f} Wh"
            )
            lines.append("-" * 96)

        for rec in self.records:
            sug: Dict[str, Any] = rec["sugeno"]
            reglas_txt: str = ", ".join(
                f"{r['regla_id']}(w={r['peso_w']:.2f}, z={r['constante_z']:.0f})"
                for r in sug.get("reglas_activadas", [])
            )
            desp_txt: str = (
                str(rec["nota_desplazamiento"])
                if rec.get("desplazado") and rec.get("nota_desplazamiento")
                else "Sin desplazamiento (144 lecturas continuas y 14 muestras históricas verificadas)."
            )
            lines.append(
                f"• {rec['etiqueta']} [{rec['corte_usado'][:16]} -> {rec['objetivo_timestamp'][:16]}]: "
                f"Prioridad = {sug['prioridad']:.2f} ({sug['categoria']}) | Reglas: {reglas_txt}"
            )
            lines.append(
                f"    Última lectura y_t={rec['ultima_lectura_t']:.1f} Wh | Real={rec['lectura_real_objetivo']:.1f} Wh | "
                f"Continuidad: {desp_txt}"
            )

        self.txt_notes.configure(state="normal")
        self.txt_notes.delete("1.0", "end")
        self.txt_notes.insert("1.0", "\n".join(lines))
        self.txt_notes.configure(state="disabled")
