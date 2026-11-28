"""Ventana 3 (Toplevel): Pruebas controladas C1–C5 + Caso de traslape C6 (Manual)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional

from matplotlib.axes import Axes
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.controllers.gui_controller import ControlledCaseEvaluation, GUIController
from src.models.sugeno_engine import SugenoResult


class ControlledWindow(tk.Toplevel):
    """Ventana modular para ejecutar y auditar las pruebas controladas C1–C6."""

    def __init__(self, master: tk.Misc, controller: GUIController) -> None:
        super().__init__(master)
        self.controller: GUIController = controller
        self.evaluations: Dict[str, ControlledCaseEvaluation] = {
            ev.spec.case_id: ev for ev in self.controller.run_all_controlled_cases()
        }

        self.title("Pruebas Controladas (C1–C5) y Caso de Traslape Manual (C6)")
        self.geometry("1260x820")
        self.minsize(1080, 700)
        self.configure(bg="#F4F6F9")

        self.txt_detail: Optional[tk.Text] = None
        self.tree_summary: Optional[ttk.Treeview] = None
        self.lbl_banner: Optional[tk.Label] = None

        self.fig: Figure = Figure(figsize=(5.6, 5.0), dpi=100)
        self.ax_exceso: Axes
        self.ax_amplitud: Axes
        self.ax_exceso, self.ax_amplitud = self.fig.subplots(2, 1)
        self.canvas: Optional[FigureCanvasTkAgg] = None

        self._build_layout()
        self._populate_summary_table()
        self.show_case("C6")

    def _build_layout(self) -> None:
        """Construye la barra de selección C1–C6, panel de traza, gráfica y tabla resumen."""
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=0)
        self.rowconfigure(2, weight=1)
        self.rowconfigure(3, weight=0)

        # --- Barra de botones para ejecutar C1–C6 y Comparativa C2 vs C4 ---
        btn_bar = ttk.Frame(self, padding=(12, 10))
        btn_bar.grid(row=0, column=0, columnspan=2, sticky="ew")

        ttk.Label(
            btn_bar,
            text="Ejecutar prueba controlada:",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side="left", padx=(0, 8))

        for case_id in ("C1", "C2", "C3", "C4", "C5", "C6"):
            label = f"{case_id} (Traslape)" if case_id == "C6" else case_id
            ttk.Button(
                btn_bar,
                text=label,
                command=lambda cid=case_id: self.show_case(cid),
            ).pack(side="left", padx=3)

        ttk.Separator(btn_bar, orient="vertical").pack(side="left", fill="y", padx=10)

        ttk.Button(
            btn_bar,
            text="Comparativa C2 vs C4",
            command=self.show_c2_vs_c4_comparison,
        ).pack(side="left", padx=3)

        # --- Banner de estado del caso actual ---
        self.lbl_banner = tk.Label(
            self,
            text="",
            font=("TkDefaultFont", 11, "bold"),
            fg="#FFFFFF",
            bg="#1E3A5F",
            anchor="w",
            padx=12,
            pady=6,
        )
        self.lbl_banner.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 8))

        # --- Izquierda: Detalle matemático y CFE paso a paso ---
        detail_frame = ttk.LabelFrame(
            self,
            text="Desglose Matemático Sugeno, Evaluación CFE y Verificación ERS",
            padding=8,
        )
        detail_frame.grid(row=2, column=0, sticky="nsew", padx=(12, 6), pady=(0, 8))
        detail_frame.columnconfigure(0, weight=1)
        detail_frame.rowconfigure(0, weight=1)

        self.txt_detail = tk.Text(
            detail_frame,
            wrap="word",
            font=("Consolas", 9),
            bg="#FFFFFF",
            relief="flat",
            padx=10,
            pady=8,
        )
        scroll_d = ttk.Scrollbar(detail_frame, orient="vertical", command=self.txt_detail.yview)
        self.txt_detail.configure(yscrollcommand=scroll_d.set, state="disabled")
        self.txt_detail.grid(row=0, column=0, sticky="nsew")
        scroll_d.grid(row=0, column=1, sticky="ns")

        # --- Derecha: Gráfica de pertenencia del caso seleccionado ---
        plot_frame = ttk.LabelFrame(
            self,
            text="Activación Difusa del Caso Controlado",
            padding=6,
        )
        plot_frame.grid(row=2, column=1, sticky="nsew", padx=(6, 12), pady=(0, 8))
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # --- Inferior: Tabla resumen de los 6 casos C1–C6 ---
        summary_frame = ttk.LabelFrame(
            self,
            text="Resumen General de Verificación (C1–C6)",
            padding=8,
        )
        summary_frame.grid(row=3, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        summary_frame.columnconfigure(0, weight=1)

        cols = ("caso", "cuantiles", "ref", "entradas", "prioridad", "cfe", "estado")
        self.tree_summary = ttk.Treeview(summary_frame, columns=cols, show="headings", height=6)
        headings = {
            "caso": "Caso",
            "cuantiles": "P10 / P50 / P90 (Wh)",
            "ref": "Ref (Wh)",
            "entradas": "Exceso / Amplitud",
            "prioridad": "Prioridad (Cat)",
            "cfe": "CFE Activas / Pendientes",
            "estado": "Verificación",
        }
        widths = {
            "caso": 165,
            "cuantiles": 140,
            "ref": 75,
            "entradas": 135,
            "prioridad": 135,
            "cfe": 270,
            "estado": 95,
        }
        for col in cols:
            self.tree_summary.heading(col, text=headings[col])
            anchor = "w" if col in {"caso", "cfe"} else "center"
            self.tree_summary.column(col, width=widths[col], anchor=anchor)

        self.tree_summary.grid(row=0, column=0, sticky="ew")
        self.tree_summary.bind("<<TreeviewSelect>>", self._on_summary_row_selected)

    def _populate_summary_table(self) -> None:
        """Llena la tabla resumen inferior con todos los casos C1–C6."""
        if self.tree_summary is None:
            return
        for item in self.tree_summary.get_children():
            self.tree_summary.delete(item)

        for case_id in ("C1", "C2", "C3", "C4", "C5", "C6"):
            ev: ControlledCaseEvaluation = self.evaluations[case_id]
            sug: SugenoResult = ev.sugeno_result
            cfe = ev.cfe_result

            cuantiles_txt: str = f"{sug.p10:.0f} / {sug.p50:.0f} / {sug.p90:.0f}"
            ref_txt: str = f"{sug.referencia:.0f}" if sug.referencia is not None else "None / 0"
            entradas_txt: str = (
                f"{sug.exceso_pct:.1f}% / {sug.amplitud_pct:.1f}%"
                if sug.calculable and sug.exceso_pct is not None and sug.amplitud_pct is not None
                else "N/A"
            )
            prio_txt: str = (
                f"{sug.prioridad:.2f} ({sug.categoria})"
                if sug.calculable and sug.prioridad is not None
                else "Sin calcular"
            )
            act_txt: str = (
                ", ".join(f"{r.regla_id}({r.activacion:.1f})" for r in cfe.recomendaciones_activas)
                or "Ninguna"
            )
            pend_txt: str = (
                f" | Confirmar: {', '.join(c.regla_id for c in cfe.datos_por_confirmar)}"
                if cfe.datos_por_confirmar
                else ""
            )
            status_txt: str = "CUMPLE" if ev.cumple_esperado else "REVISAR"

            self.tree_summary.insert(
                "",
                "end",
                iid=case_id,
                values=(
                    ev.spec.nombre,
                    cuantiles_txt,
                    ref_txt,
                    entradas_txt,
                    prio_txt,
                    act_txt + pend_txt,
                    status_txt,
                ),
            )

    def _on_summary_row_selected(self, _event: tk.Event) -> None:
        """Muestra el detalle del caso seleccionado al hacer clic en la tabla resumen."""
        if self.tree_summary is None:
            return
        selected = self.tree_summary.selection()
        if selected:
            self.show_case(selected[0])

    def show_case(self, case_id: str) -> None:
        """Renderiza el desglose matemático, CFE y gráficas del caso C1–C6 seleccionado."""
        ev: ControlledCaseEvaluation = self.evaluations[case_id]
        sug: SugenoResult = ev.sugeno_result
        cfe = ev.cfe_result

        if self.lbl_banner is not None:
            badge = "CUMPLE ERS" if ev.cumple_esperado else "REVISAR"
            bg = "#1B7A43" if ev.cumple_esperado else "#B91C1C"
            self.lbl_banner.configure(
                text=f"  {ev.spec.nombre}   |   Estado: {badge}",
                bg=bg,
            )

        lines: List[str] = [
            f"DESCRIPCIÓN: {ev.spec.descripcion}",
            f"SALIDA ESPERADA (ERS 5.2): {ev.spec.salida_esperada}",
            f"VERIFICACIÓN AUTOMÁTICA: {ev.detalle_verificacion}",
            "=" * 78,
            f"ENTRADAS DE PRONÓSTICO: P10={sug.p10:.2f} Wh | P50={sug.p50:.2f} Wh | P90={sug.p90:.2f} Wh",
            f"CONSUMO HABITUAL (REF): {f'{sug.referencia:.2f} Wh' if sug.referencia is not None else 'None / 0 (Faltante)'}",
            "",
        ]

        if not sug.calculable:
            lines.append(">>> MANEJO DE REFERENCIA FALTANTE / CERO (CASO C5) <<<")
            lines.append(f"  {sug.mensaje_estado}")
            lines.append(
                f"  Pronóstico visible para el usuario: P10={sug.p10:.0f} Wh, "
                f"P50={sug.p50:.0f} Wh, P90={sug.p90:.0f} Wh."
            )
            lines.append("  Prioridad Sugeno: Sin calcular (protección contra división por cero).")
        else:
            lines.append("1. CÁLCULO DE VARIABLES DIFUSAS:")
            lines.append(
                f"   Exceso (%)   = max(0, ({sug.p50:.2f} - {sug.referencia:.2f}) / {sug.referencia:.2f} * 100) "
                f"= {sug.exceso_pct:.2f}%"
            )
            lines.append(
                f"   Amplitud (%) = ({sug.p90:.2f} - {sug.p10:.2f}) / {sug.referencia:.2f} * 100 "
                f"= {sug.amplitud_pct:.2f}%"
            )
            lines.append("")
            lines.append("2. GRADOS DE PERTENENCIA (FUSIFICACIÓN):")
            lines.append(
                f"   Exceso   : bajo={sug.pertenencias_exceso['bajo']:.4f}, "
                f"medio={sug.pertenencias_exceso['medio']:.4f}, "
                f"alto={sug.pertenencias_exceso['alto']:.4f}"
            )
            lines.append(
                f"   Amplitud : estrecha={sug.pertenencias_amplitud['estrecha']:.4f}, "
                f"media={sug.pertenencias_amplitud['media']:.4f}, "
                f"amplia={sug.pertenencias_amplitud['amplia']:.4f}"
            )
            lines.append("")
            lines.append(f"3. REGLAS SUGENO ACTIVADAS ({len(sug.reglas_activadas)} regla(s)):")
            for r in sug.reglas_activadas:
                lines.append(
                    f"   • {r.regla_id} ({r.termino_exceso}, {r.termino_amplitud}): "
                    f"w = min({r.mu_exceso:.2f}, {r.mu_amplitud:.2f}) = {r.peso_w:.4f} | "
                    f"z = {r.constante_z:.0f} | w*z = {r.producto_wz:.4f}"
                )
            lines.append("")
            lines.append("4. DESFUSIFICACIÓN (PROMEDIO PONDERADO):")
            num_terms: str = " + ".join(
                f"({r.peso_w:.2f}*{r.constante_z:.0f})" for r in sug.reglas_activadas
            )
            den_terms: str = " + ".join(f"{r.peso_w:.2f}" for r in sug.reglas_activadas)
            lines.append(f"   Numerador   = {num_terms} = {sug.numerador:.4f}")
            lines.append(f"   Denominador = {den_terms} = {sug.denominador:.4f}")
            lines.append(
                f"   Prioridad   = {sug.numerador:.4f} / {sug.denominador:.4f} "
                f"= {sug.prioridad:.2f}  -->  Categoría: {sug.categoria}"
            )

        lines.append("")
        lines.append("=" * 78)
        lines.append("5. EVALUACIÓN DEL MÓDULO CFE:")
        if not cfe.recomendaciones_activas:
            lines.append("   Recomendaciones activas: Ninguna.")
        else:
            for idx, rec in enumerate(cfe.recomendaciones_activas, start=1):
                lines.append(
                    f"   {idx}. [{rec.regla_id}] {rec.equipo_habito} (μ={rec.activacion:.2f}): "
                    f"{rec.accion_recomendada}"
                )
        if cfe.datos_por_confirmar:
            lines.append("   Datos por confirmar (hechos 'Desconocido'):")
            for item in cfe.datos_por_confirmar:
                lines.append(f"     - [{item.regla_id}] {item.mensaje}")
        else:
            lines.append("   Datos por confirmar: Ninguno.")

        self._set_detail_text("\n".join(lines))
        self._render_case_plot(sug, title_prefix=ev.spec.nombre)

    def show_c2_vs_c4_comparison(self) -> None:
        """Muestra la comparativa explícita lado a lado entre C2 y C4 (dato desconocido)."""
        ev_c2: ControlledCaseEvaluation = self.evaluations["C2"]
        ev_c4: ControlledCaseEvaluation = self.evaluations["C4"]

        if self.lbl_banner is not None:
            self.lbl_banner.configure(
                text="  COMPARATIVA EXPLÍCITA: C2 (Exceso con A/A=21 °C) vs C4 (Temperatura A/A Desconocida)",
                bg="#1E3A5F",
            )

        lines: List[str] = [
            "COMPARATIVA DE DESACOPLAMIENTO Y MANEJO DE DATOS DESCONOCIDOS (C2 vs C4)",
            "=" * 78,
            "",
            "1. ENTRADAS ENERGÉTICAS Y PRIORIDAD SUGENO (IDÉNTICAS EN AMBOS CASOS):",
            f"   C2 -> P10/P50/P90 = 96/120/144 Wh, Ref = 80 Wh  ==>  Prioridad = {ev_c2.sugeno_result.prioridad:.2f} ({ev_c2.sugeno_result.categoria})",
            f"   C4 -> P10/P50/P90 = 96/120/144 Wh, Ref = 80 Wh  ==>  Prioridad = {ev_c4.sugeno_result.prioridad:.2f} ({ev_c4.sugeno_result.categoria})",
            "   Conclusión: El motor difuso Sugeno es estrictamente independiente de los hechos",
            "   desconocidos del módulo CFE, preservando exactamente la prioridad 55.00 (Media).",
            "",
            "2. CONTRASTE EN RECOMENDACIONES CFE:",
            "   --- CASO C2 (aa_encendido='Sí', aa_temp_c=21.0 °C, electronicos_standby='Sí') ---",
        ]
        for idx, rec in enumerate(ev_c2.cfe_result.recomendaciones_activas, start=1):
            lines.append(
                f"     {idx}. [{rec.regla_id}] {rec.equipo_habito} | μ = {rec.activacion:.2f} | {rec.detalle_activacion}"
            )
        lines.append("     Datos por confirmar: Ninguno.")
        lines.append("")
        lines.append(
            "   --- CASO C4 (aa_encendido='Sí', aa_temp_c='Desconocido', electronicos_standby='Sí') ---"
        )
        for idx, rec in enumerate(ev_c4.cfe_result.recomendaciones_activas, start=1):
            lines.append(
                f"     {idx}. [{rec.regla_id}] {rec.equipo_habito} | μ = {rec.activacion:.2f} | {rec.detalle_activacion}"
            )
        lines.append("     Regla CFE-01: NO SE ACTIVA (evita falsas recomendaciones sin temperatura).")
        lines.append("     Datos por confirmar:")
        for item in ev_c4.cfe_result.datos_por_confirmar:
            lines.append(f"       * [{item.regla_id}] {item.mensaje}")

        self._set_detail_text("\n".join(lines))
        self._render_case_plot(ev_c2.sugeno_result, title_prefix="C2 / C4 (Exceso 50%, Amplitud 60%)")

    def _render_case_plot(self, sug: SugenoResult, title_prefix: str) -> None:
        """Grafica las funciones de pertenencia para el caso controlado seleccionado."""
        self.ax_exceso.clear()
        self.ax_amplitud.clear()

        if not sug.calculable or sug.exceso_pct is None or sug.amplitud_pct is None:
            for ax in (self.ax_exceso, self.ax_amplitud):
                ax.text(
                    0.5,
                    0.5,
                    "Sin referencia habitual (None / 0)\n"
                    f"P10={sug.p10:.0f} | P50={sug.p50:.0f} | P90={sug.p90:.0f} Wh\n"
                    "Prioridad Sugeno sin calcular",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="#6B7280",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
            self.ax_exceso.set_title(f"{title_prefix} — Exceso (%)", fontsize=9, fontweight="bold")
            self.ax_amplitud.set_title(f"{title_prefix} — Amplitud (%)", fontsize=9, fontweight="bold")
            self.fig.tight_layout()
            if self.canvas is not None:
                self.canvas.draw()
            return

        ex_val: float = sug.exceso_pct
        amp_val: float = sug.amplitud_pct
        max_ex: float = max(110.0, ex_val + 15.0)
        max_amp: float = max(110.0, amp_val + 15.0)
        ex_grid, ex_curves, amp_grid, amp_curves = self.controller.get_sugeno_curves(max_ex, max_amp)

        palette_ex: Dict[str, str] = {"bajo": "#16A34A", "medio": "#D97706", "alto": "#DC2626"}
        palette_amp: Dict[str, str] = {"estrecha": "#2563EB", "media": "#7C3AED", "amplia": "#DB2777"}

        for term, curve in ex_curves.items():
            self.ax_exceso.plot(ex_grid, curve, label=term, color=palette_ex[term], linewidth=1.8)
        self.ax_exceso.axvline(ex_val, color="#111827", linestyle="--", linewidth=1.5)
        for term, mu_v in sug.pertenencias_exceso.items():
            if mu_v > 0.0:
                self.ax_exceso.scatter([ex_val], [mu_v], color=palette_ex[term], edgecolor="#111827", s=50, zorder=5)
                self.ax_exceso.annotate(
                    f"{term}: {mu_v:.2f}",
                    xy=(ex_val, mu_v),
                    xytext=(6, 2 if mu_v < 0.85 else -12),
                    textcoords="offset points",
                    fontsize=8,
                    fontweight="bold",
                    color=palette_ex[term],
                )
        self.ax_exceso.set_title(f"{title_prefix} — Exceso = {ex_val:.1f}%", fontsize=9, fontweight="bold")
        self.ax_exceso.set_ylim(-0.05, 1.12)
        self.ax_exceso.set_xlim(0.0, max_ex)
        self.ax_exceso.grid(True, linestyle=":", alpha=0.5)
        self.ax_exceso.legend(loc="upper right", fontsize=7)

        for term, curve in amp_curves.items():
            self.ax_amplitud.plot(amp_grid, curve, label=term, color=palette_amp[term], linewidth=1.8)
        self.ax_amplitud.axvline(amp_val, color="#111827", linestyle="--", linewidth=1.5)
        for term, mu_v in sug.pertenencias_amplitud.items():
            if mu_v > 0.0:
                self.ax_amplitud.scatter([amp_val], [mu_v], color=palette_amp[term], edgecolor="#111827", s=50, zorder=5)
                self.ax_amplitud.annotate(
                    f"{term}: {mu_v:.2f}",
                    xy=(amp_val, mu_v),
                    xytext=(6, 2 if mu_v < 0.85 else -12),
                    textcoords="offset points",
                    fontsize=8,
                    fontweight="bold",
                    color=palette_amp[term],
                )
        self.ax_amplitud.set_title(f"{title_prefix} — Amplitud = {amp_val:.1f}%", fontsize=9, fontweight="bold")
        self.ax_amplitud.set_ylim(-0.05, 1.12)
        self.ax_amplitud.set_xlim(0.0, max_amp)
        self.ax_amplitud.grid(True, linestyle=":", alpha=0.5)
        self.ax_amplitud.legend(loc="upper right", fontsize=7)

        self.fig.tight_layout()
        if self.canvas is not None:
            self.canvas.draw()

    def _set_detail_text(self, content: str) -> None:
        """Actualiza el cuadro de texto de detalle."""
        if self.txt_detail is None:
            return
        self.txt_detail.configure(state="normal")
        self.txt_detail.delete("1.0", "end")
        self.txt_detail.insert("1.0", content)
        self.txt_detail.configure(state="disabled")
