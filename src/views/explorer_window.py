"""Ventana 1 (Toplevel): Explorador temporal, hechos CFE y gráfica Sugeno en vivo."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable, Dict, List, Optional

from matplotlib.axes import Axes
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.controllers.gui_controller import DiagnosticResponse, GUIController
from src.models.cfe_rules_engine import CFEFacts, VALID_TRI_STATES
from src.models.sugeno_engine import SugenoResult


CATEGORY_COLORS: Dict[str, str] = {
    "Baja": "#1B7A43",
    "Media": "#C77700",
    "Alta": "#B91C1C",
}


class ExplorerWindow(tk.Toplevel):
    """Ventana modular para explorar cortes temporales en caché, hechos CFE y gráfica Sugeno."""

    def __init__(self, master: tk.Misc, controller: GUIController) -> None:
        super().__init__(master)
        self.controller: GUIController = controller

        self.title("Explorador Temporal, Hechos CFE y Sistema Difuso Sugeno")
        self.geometry("1280x820")
        self.minsize(1100, 720)
        self.configure(bg="#F4F6F9")

        # Variables de estado de UI
        self._cut_labels: List[str] = self.controller.get_cut_display_labels()
        self.var_selected_cut: tk.StringVar = tk.StringVar(
            value=self._cut_labels[0] if self._cut_labels else ""
        )
        self.var_filter: tk.StringVar = tk.StringVar(value="")

        self.var_aa_encendido: tk.StringVar = tk.StringVar(value="No")
        self.var_aa_temp: tk.StringVar = tk.StringVar(value="22.0")
        self.var_aa_temp_unknown: tk.BooleanVar = tk.BooleanVar(value=False)
        self.var_luces: tk.StringVar = tk.StringVar(value="No")
        self.var_habitacion_vacia: tk.StringVar = tk.StringVar(value="No")
        self.var_standby: tk.StringVar = tk.StringVar(value="No")
        self.var_plancha: tk.StringVar = tk.StringVar(value="No")

        # Referencias a widgets que se actualizan dinámicamente
        self.combo_cuts: Optional[ttk.Combobox] = None
        self.entry_temp: Optional[ttk.Entry] = None
        self.chk_temp_unknown: Optional[ttk.Checkbutton] = None
        self.lbl_summary_values: Dict[str, ttk.Label] = {}
        self.lbl_priority_badge: Optional[tk.Label] = None
        self.txt_sugeno_trace: Optional[tk.Text] = None
        self.txt_cfe_output: Optional[tk.Text] = None

        self.fig: Figure = Figure(figsize=(8.6, 3.5), dpi=100)
        self.ax_exceso: Axes
        self.ax_amplitud: Axes
        self.ax_exceso, self.ax_amplitud = self.fig.subplots(1, 2)
        self.canvas: Optional[FigureCanvasTkAgg] = None

        self._build_layout()
        self._select_default_cut()
        self._update_temp_controls_state()
        self.evaluate_current_selection()

    def _build_layout(self) -> None:
        """Construye la disposición principal de controles, resumen, gráficas y traza."""
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)

        # --- Barra superior: selector de cortes ---
        top_frame = ttk.Frame(self, padding=(12, 10))
        top_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        top_frame.columnconfigure(1, weight=1)

        ttk.Label(
            top_frame,
            text="Corte temporal (t):",
            font=("TkDefaultFont", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.combo_cuts = ttk.Combobox(
            top_frame,
            textvariable=self.var_selected_cut,
            values=self._cut_labels,
            state="readonly",
            width=52,
        )
        self.combo_cuts.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.combo_cuts.bind("<<ComboboxSelected>>", lambda _e: self.evaluate_current_selection())

        ttk.Label(top_frame, text="Filtrar fecha (ej. 2016-03):").grid(
            row=0, column=2, sticky="e", padx=(8, 6)
        )
        entry_filter = ttk.Entry(top_frame, textvariable=self.var_filter, width=16)
        entry_filter.grid(row=0, column=3, sticky="w", padx=(0, 8))
        entry_filter.bind("<KeyRelease>", lambda _e: self._apply_cut_filter())

        ttk.Button(
            top_frame,
            text="Evaluar Diagnóstico",
            command=self.evaluate_current_selection,
        ).grid(row=0, column=4, sticky="e")

        # --- Panel izquierdo: Hechos CFE + Resumen numérico ---
        left_frame = ttk.Frame(self, padding=(12, 0, 8, 12))
        left_frame.grid(row=1, column=0, sticky="nsew")
        left_frame.rowconfigure(1, weight=1)

        self._build_cfe_controls_panel(left_frame)
        self._build_summary_panel(left_frame)

        # --- Panel derecho: Gráfica Matplotlib Sugeno + Traza detallada ---
        right_frame = ttk.Frame(self, padding=(4, 0, 12, 12))
        right_frame.grid(row=1, column=1, sticky="nsew")
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)
        right_frame.rowconfigure(1, weight=1)

        plot_frame = ttk.LabelFrame(
            right_frame,
            text="Funciones de Pertenencia Sugeno y Activación Actual (μ)",
            padding=6,
        )
        plot_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # Notebook inferior para traza Sugeno y recomendaciones CFE
        notebook = ttk.Notebook(right_frame)
        notebook.grid(row=1, column=0, sticky="nsew")

        tab_sugeno = ttk.Frame(notebook, padding=6)
        tab_cfe = ttk.Frame(notebook, padding=6)
        notebook.add(tab_sugeno, text="Traza Matemática Sugeno")
        notebook.add(tab_cfe, text="Recomendaciones CFE y Datos por Confirmar")

        tab_sugeno.columnconfigure(0, weight=1)
        tab_sugeno.rowconfigure(0, weight=1)
        self.txt_sugeno_trace = tk.Text(
            tab_sugeno,
            wrap="word",
            font=("Consolas", 9),
            bg="#FFFFFF",
            relief="flat",
            padx=8,
            pady=6,
        )
        scroll_sug = ttk.Scrollbar(tab_sugeno, orient="vertical", command=self.txt_sugeno_trace.yview)
        self.txt_sugeno_trace.configure(yscrollcommand=scroll_sug.set, state="disabled")
        self.txt_sugeno_trace.grid(row=0, column=0, sticky="nsew")
        scroll_sug.grid(row=0, column=1, sticky="ns")

        tab_cfe.columnconfigure(0, weight=1)
        tab_cfe.rowconfigure(0, weight=1)
        self.txt_cfe_output = tk.Text(
            tab_cfe,
            wrap="word",
            font=("TkDefaultFont", 10),
            bg="#FFFFFF",
            relief="flat",
            padx=8,
            pady=6,
        )
        scroll_cfe = ttk.Scrollbar(tab_cfe, orient="vertical", command=self.txt_cfe_output.yview)
        self.txt_cfe_output.configure(yscrollcommand=scroll_cfe.set, state="disabled")
        self.txt_cfe_output.grid(row=0, column=0, sticky="nsew")
        scroll_cfe.grid(row=0, column=1, sticky="ns")

    def _build_cfe_controls_panel(self, parent: ttk.Frame) -> None:
        """Crea los controles interactivos para los hechos observables del módulo CFE."""
        cfe_box = ttk.LabelFrame(
            parent,
            text="Hechos Observables del Hogar (Módulo CFE)",
            padding=10,
        )
        cfe_box.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        cfe_box.columnconfigure(1, weight=1)

        def add_tri_row(
            row_idx: int,
            label_text: str,
            var: tk.StringVar,
            on_change: Optional[Callable[[], None]] = None,
        ) -> None:
            ttk.Label(cfe_box, text=label_text).grid(
                row=row_idx, column=0, sticky="w", pady=3, padx=(0, 8)
            )
            cb = ttk.Combobox(
                cfe_box,
                textvariable=var,
                values=list(VALID_TRI_STATES),
                state="readonly",
                width=14,
            )
            cb.grid(row=row_idx, column=1, sticky="ew", pady=3)
            if on_change is not None:
                cb.bind("<<ComboboxSelected>>", lambda _e: on_change())
            else:
                cb.bind("<<ComboboxSelected>>", lambda _e: self.evaluate_current_selection())

        add_tri_row(
            0,
            "Aire acondicionado encendido:",
            self.var_aa_encendido,
            on_change=self._on_aa_status_changed,
        )

        # Temperatura A/A + Checkbox Desconocido
        ttk.Label(cfe_box, text="Temperatura A/A (°C):").grid(
            row=1, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        temp_sub = ttk.Frame(cfe_box)
        temp_sub.grid(row=1, column=1, sticky="ew", pady=3)
        self.entry_temp = ttk.Entry(temp_sub, textvariable=self.var_aa_temp, width=8)
        self.entry_temp.pack(side="left", padx=(0, 6))
        self.entry_temp.bind("<Return>", lambda _e: self.evaluate_current_selection())

        self.chk_temp_unknown = ttk.Checkbutton(
            temp_sub,
            text="Desconocido",
            variable=self.var_aa_temp_unknown,
            command=self._on_temp_unknown_toggled,
        )
        self.chk_temp_unknown.pack(side="left")

        add_tri_row(2, "Luces encendidas:", self.var_luces)
        add_tri_row(3, "Habitación vacía:", self.var_habitacion_vacia)
        add_tri_row(4, "Electrónicos en stand-by:", self.var_standby)
        add_tri_row(5, "Plancha en horario pico:", self.var_plancha)

        btn_row = ttk.Frame(cfe_box)
        btn_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(
            btn_row,
            text="Aplicar Hechos CFE",
            command=self.evaluate_current_selection,
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Button(
            btn_row,
            text="Reiniciar a 'No'",
            command=self._reset_cfe_facts,
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

    def _build_summary_panel(self, parent: ttk.Frame) -> None:
        """Crea el panel lateral con cuantiles, referencia, prioridad y evaluación real."""
        sum_box = ttk.LabelFrame(
            parent,
            text="Resumen del Diagnóstico del Corte",
            padding=10,
        )
        sum_box.grid(row=1, column=0, sticky="nsew")
        sum_box.columnconfigure(1, weight=1)

        self.lbl_priority_badge = tk.Label(
            sum_box,
            text="PRIORIDAD: --",
            font=("TkDefaultFont", 12, "bold"),
            fg="#FFFFFF",
            bg="#4B5563",
            padx=10,
            pady=8,
        )
        self.lbl_priority_badge.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))

        fields: List[tuple[str, str]] = [
            ("corte", "Corte (t):"),
            ("objetivo", "Objetivo (t + 10 min):"),
            ("p10", "Pronóstico P10 (Wh):"),
            ("p50", "Pronóstico P50 (Wh):"),
            ("p90", "Pronóstico P90 (Wh):"),
            ("referencia", "Consumo habitual 14d (Wh):"),
            ("exceso", "Exceso de consumo (%):"),
            ("amplitud", "Amplitud relativa (%):"),
            ("real", "Lectura real post-diag (Wh):"),
            ("ae_chronos", "Error Abs. Chronos (Wh):"),
            ("ae_base", "Error Abs. Persistencia (Wh):"),
        ]

        for idx, (key, label_txt) in enumerate(fields, start=1):
            ttk.Label(sum_box, text=label_txt, font=("TkDefaultFont", 9, "bold")).grid(
                row=idx, column=0, sticky="w", pady=2, padx=(0, 8)
            )
            val_lbl = ttk.Label(sum_box, text="--", font=("TkDefaultFont", 9))
            val_lbl.grid(row=idx, column=1, sticky="e", pady=2)
            self.lbl_summary_values[key] = val_lbl

    def _select_default_cut(self) -> None:
        """Selecciona H1 como corte inicial si está disponible; si no, el primer corte."""
        if not self._cut_labels:
            return
        for label in self._cut_labels:
            if "[H1." in label:
                self.var_selected_cut.set(label)
                return
        self.var_selected_cut.set(self._cut_labels[0])

    def _apply_cut_filter(self) -> None:
        """Filtra los cortes del combobox por coincidencia de texto (fecha/hora/caso)."""
        if self.combo_cuts is None:
            return
        query: str = self.var_filter.get().strip().lower()
        filtered: List[str] = (
            [lbl for lbl in self._cut_labels if query in lbl.lower()]
            if query
            else list(self._cut_labels)
        )
        self.combo_cuts.configure(values=filtered)
        if filtered and self.var_selected_cut.get() not in filtered:
            self.var_selected_cut.set(filtered[0])
            self.evaluate_current_selection()

    def _on_aa_status_changed(self) -> None:
        """Actualiza el estado habilitado del campo de temperatura y reevalúa."""
        self._update_temp_controls_state()
        self.evaluate_current_selection()

    def _on_temp_unknown_toggled(self) -> None:
        """Habilita/deshabilita la entrada numérica de temperatura según el checkbox."""
        self._update_temp_controls_state()
        self.evaluate_current_selection()

    def _update_temp_controls_state(self) -> None:
        """Controla si los widgets de temperatura del A/A están activos."""
        if self.entry_temp is None or self.chk_temp_unknown is None:
            return
        aa_on: bool = self.var_aa_encendido.get() == "Sí"
        if not aa_on:
            self.entry_temp.configure(state="disabled")
            self.chk_temp_unknown.configure(state="disabled")
        else:
            self.chk_temp_unknown.configure(state="normal")
            self.entry_temp.configure(
                state="disabled" if self.var_aa_temp_unknown.get() else "normal"
            )

    def _reset_cfe_facts(self) -> None:
        """Restablece todos los hechos CFE a 'No' y actualiza el diagnóstico."""
        self.var_aa_encendido.set("No")
        self.var_aa_temp.set("22.0")
        self.var_aa_temp_unknown.set(False)
        self.var_luces.set("No")
        self.var_habitacion_vacia.set("No")
        self.var_standby.set("No")
        self.var_plancha.set("No")
        self._update_temp_controls_state()
        self.evaluate_current_selection()

    def evaluate_current_selection(self) -> None:
        """Recoge entradas de la vista, consulta al controlador y refresca paneles y gráficas."""
        selected_label: str = self.var_selected_cut.get()
        if not selected_label:
            return

        try:
            aa_temp: Optional[float] = self.controller.parse_temperature_input(
                aa_encendido=self.var_aa_encendido.get(),
                temp_text=self.var_aa_temp.get(),
                temp_unknown=self.var_aa_temp_unknown.get(),
            )
        except ValueError as exc:
            messagebox.showwarning("Dato de temperatura inválido", str(exc), parent=self)
            return

        facts = CFEFacts(
            aa_encendido=self.var_aa_encendido.get(),
            aa_temp_c=aa_temp,
            luces_encendidas=self.var_luces.get(),
            habitacion_vacia=self.var_habitacion_vacia.get(),
            electronicos_standby=self.var_standby.get(),
            plancha_horario_pico=self.var_plancha.get(),
        )

        try:
            response: DiagnosticResponse = self.controller.evaluate_cached_cut(selected_label, facts)
        except Exception as exc:
            messagebox.showerror("Error al evaluar corte", str(exc), parent=self)
            return

        self._render_summary(response)
        self._render_sugeno_plot(response.sugeno_result)
        self._render_sugeno_trace(response)
        self._render_cfe_text(response)

    def _render_summary(self, response: DiagnosticResponse) -> None:
        """Actualiza el panel numérico lateral y la insignia de prioridad."""
        rec: Dict[str, object] = response.cut_record
        sug: SugenoResult = response.sugeno_result

        if self.lbl_priority_badge is not None:
            if sug.calculable and sug.prioridad is not None and sug.categoria is not None:
                color: str = CATEGORY_COLORS.get(sug.categoria, "#4B5563")
                self.lbl_priority_badge.configure(
                    text=f"PRIORIDAD: {sug.prioridad:.2f} / 100  ({sug.categoria.upper()})",
                    bg=color,
                )
            else:
                self.lbl_priority_badge.configure(
                    text="PRIORIDAD: SIN CALCULAR",
                    bg="#6B7280",
                )

        self.lbl_summary_values["corte"].configure(text=str(rec.get("corte_usado", "--"))[:16])
        self.lbl_summary_values["objetivo"].configure(
            text=str(rec.get("objetivo_timestamp", "--"))[:16]
        )
        self.lbl_summary_values["p10"].configure(text=f"{sug.p10:.2f}")
        self.lbl_summary_values["p50"].configure(text=f"{sug.p50:.2f}")
        self.lbl_summary_values["p90"].configure(text=f"{sug.p90:.2f}")
        self.lbl_summary_values["referencia"].configure(
            text=f"{sug.referencia:.2f}" if sug.referencia is not None else "N/A"
        )
        self.lbl_summary_values["exceso"].configure(
            text=f"{sug.exceso_pct:.2f}%" if sug.exceso_pct is not None else "N/A"
        )
        self.lbl_summary_values["amplitud"].configure(
            text=f"{sug.amplitud_pct:.2f}%" if sug.amplitud_pct is not None else "N/A"
        )

        real_val = rec.get("lectura_real_objetivo")
        ae_ch = rec.get("ae_chronos")
        ae_bs = rec.get("ae_base")
        self.lbl_summary_values["real"].configure(
            text=f"{float(real_val):.2f}" if real_val is not None else "No disponible"
        )
        self.lbl_summary_values["ae_chronos"].configure(
            text=f"{float(ae_ch):.2f}" if ae_ch is not None else "N/A"
        )
        self.lbl_summary_values["ae_base"].configure(
            text=f"{float(ae_bs):.2f}" if ae_bs is not None else "N/A"
        )

    def _render_sugeno_plot(self, sug: SugenoResult) -> None:
        """Dibuja las 2 subgráficas de funciones de pertenencia con líneas punteadas y marcas μ."""
        self.ax_exceso.clear()
        self.ax_amplitud.clear()

        ex_val: float = sug.exceso_pct if sug.exceso_pct is not None else 0.0
        amp_val: float = sug.amplitud_pct if sug.amplitud_pct is not None else 0.0

        max_ex: float = max(110.0, ex_val + 15.0)
        max_amp: float = max(110.0, amp_val + 15.0)
        ex_grid, ex_curves, amp_grid, amp_curves = self.controller.get_sugeno_curves(
            max_exceso=max_ex,
            max_amplitud=max_amp,
        )

        palette_ex: Dict[str, str] = {"bajo": "#16A34A", "medio": "#D97706", "alto": "#DC2626"}
        palette_amp: Dict[str, str] = {"estrecha": "#2563EB", "media": "#7C3AED", "amplia": "#DB2777"}

        # Subgráfica 1: Exceso de consumo (%)
        for term, curve in ex_curves.items():
            color = palette_ex[term]
            self.ax_exceso.plot(ex_grid, curve, label=term, color=color, linewidth=2.0)
            self.ax_exceso.fill_between(ex_grid, 0, curve, color=color, alpha=0.08)

        if sug.calculable and sug.exceso_pct is not None:
            self.ax_exceso.axvline(
                x=ex_val,
                color="#111827",
                linestyle="--",
                linewidth=1.6,
                label=f"Exceso = {ex_val:.2f}%",
            )
            for term, mu_val in sug.pertenencias_exceso.items():
                color = palette_ex[term]
                size = 55 if mu_val > 0.0 else 25
                self.ax_exceso.scatter([ex_val], [mu_val], color=color, edgecolor="#111827", s=size, zorder=5)
                if mu_val > 0.0:
                    self.ax_exceso.annotate(
                        f"{term}: μ={mu_val:.2f}",
                        xy=(ex_val, mu_val),
                        xytext=(6, 4 if mu_val < 0.88 else -14),
                        textcoords="offset points",
                        fontsize=8,
                        fontweight="bold",
                        color=color,
                        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "alpha": 0.85},
                    )

        self.ax_exceso.set_title("Entrada 1: Exceso de Consumo (%)", fontsize=10, fontweight="bold")
        self.ax_exceso.set_xlabel("Exceso (%)")
        self.ax_exceso.set_ylabel("Grado de pertenencia (μ)")
        self.ax_exceso.set_xlim(0.0, max_ex)
        self.ax_exceso.set_ylim(-0.05, 1.12)
        self.ax_exceso.grid(True, linestyle=":", alpha=0.5)
        self.ax_exceso.legend(loc="upper right", fontsize=8)

        # Subgráfica 2: Amplitud relativa (%)
        for term, curve in amp_curves.items():
            color = palette_amp[term]
            self.ax_amplitud.plot(amp_grid, curve, label=term, color=color, linewidth=2.0)
            self.ax_amplitud.fill_between(amp_grid, 0, curve, color=color, alpha=0.08)

        if sug.calculable and sug.amplitud_pct is not None:
            self.ax_amplitud.axvline(
                x=amp_val,
                color="#111827",
                linestyle="--",
                linewidth=1.6,
                label=f"Amplitud = {amp_val:.2f}%",
            )
            for term, mu_val in sug.pertenencias_amplitud.items():
                color = palette_amp[term]
                size = 55 if mu_val > 0.0 else 25
                self.ax_amplitud.scatter([amp_val], [mu_val], color=color, edgecolor="#111827", s=size, zorder=5)
                if mu_val > 0.0:
                    self.ax_amplitud.annotate(
                        f"{term}: μ={mu_val:.2f}",
                        xy=(amp_val, mu_val),
                        xytext=(6, 4 if mu_val < 0.88 else -14),
                        textcoords="offset points",
                        fontsize=8,
                        fontweight="bold",
                        color=color,
                        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "alpha": 0.85},
                    )

        self.ax_amplitud.set_title("Entrada 2: Amplitud Relativa de Banda (%)", fontsize=10, fontweight="bold")
        self.ax_amplitud.set_xlabel("Amplitud relativa (%)")
        self.ax_amplitud.set_ylabel("Grado de pertenencia (μ)")
        self.ax_amplitud.set_xlim(0.0, max_amp)
        self.ax_amplitud.set_ylim(-0.05, 1.12)
        self.ax_amplitud.grid(True, linestyle=":", alpha=0.5)
        self.ax_amplitud.legend(loc="upper right", fontsize=8)

        self.fig.tight_layout()
        if self.canvas is not None:
            self.canvas.draw()

    def _render_sugeno_trace(self, response: DiagnosticResponse) -> None:
        """Escribe la traza matemática completa del motor Sugeno en la pestaña de texto."""
        if self.txt_sugeno_trace is None:
            return
        sug: SugenoResult = response.sugeno_result
        lines: List[str] = []

        if not sug.calculable:
            lines.append(f"ESTADO: {sug.mensaje_estado}")
            lines.append(f"Cuantiles disponibles: P10={sug.p10:.2f}, P50={sug.p50:.2f}, P90={sug.p90:.2f} Wh")
        else:
            lines.append("=== 1. FUSIFICACIÓN DE ENTRADAS ===")
            lines.append(
                f"  Exceso ({sug.exceso_pct:.2f}%): "
                f"bajo={sug.pertenencias_exceso['bajo']:.4f} | "
                f"medio={sug.pertenencias_exceso['medio']:.4f} | "
                f"alto={sug.pertenencias_exceso['alto']:.4f}"
            )
            lines.append(
                f"  Amplitud ({sug.amplitud_pct:.2f}%): "
                f"estrecha={sug.pertenencias_amplitud['estrecha']:.4f} | "
                f"media={sug.pertenencias_amplitud['media']:.4f} | "
                f"amplia={sug.pertenencias_amplitud['amplia']:.4f}"
            )
            lines.append("")
            lines.append("=== 2. REGLAS ACTIVADAS (AND = min) ===")
            lines.append(
                f"  {'Regla':<6} {'Exceso':<8} {'Amplitud':<10} {'μ_ex':>7} {'μ_amp':>7} "
                f"{'w_i':>7} {'z_i':>6} {'w_i*z_i':>9}"
            )
            lines.append("  " + "-" * 68)
            for r in sug.reglas_activadas:
                lines.append(
                    f"  {r.regla_id:<6} {r.termino_exceso:<8} {r.termino_amplitud:<10} "
                    f"{r.mu_exceso:>7.4f} {r.mu_amplitud:>7.4f} {r.peso_w:>7.4f} "
                    f"{r.constante_z:>6.1f} {r.producto_wz:>9.4f}"
                )
                lines.append(f"         Justificación: {r.justificacion}")
            lines.append("")
            lines.append("=== 3. DESFUSIFICACIÓN (PROMEDIO PONDERADO SUGENO ORDEN CERO) ===")
            lines.append(f"  Numerador   Σ(w_i * z_i) = {sug.numerador:.6f}")
            lines.append(f"  Denominador Σ(w_i)       = {sug.denominador:.6f}")
            lines.append(
                f"  Prioridad final          = {sug.numerador:.6f} / {sug.denominador:.6f} "
                f"= {sug.prioridad:.2f}  --> Categoría: {sug.categoria}"
            )

        self._set_text_widget(self.txt_sugeno_trace, "\n".join(lines))

    def _render_cfe_text(self, response: DiagnosticResponse) -> None:
        """Renderiza las recomendaciones activas CFE (ordenadas) y los datos por confirmar."""
        if self.txt_cfe_output is None:
            return
        cfe = response.cfe_result
        lines: List[str] = []

        lines.append("RECOMENDACIONES ACTIVAS CFE (ordenadas por μ descendente y jerarquía CFE-01 > CFE-04 > CFE-03 > CFE-02)")
        lines.append("-" * 82)
        if not cfe.recomendaciones_activas:
            lines.append("  No se activaron recomendaciones de ahorro CFE con los hechos reportados.")
        else:
            for idx, rec in enumerate(cfe.recomendaciones_activas, start=1):
                lines.append(
                    f"  {idx}. [{rec.regla_id}] {rec.equipo_habito} ({rec.tipo_regla}) — Activación μ = {rec.activacion:.4f}"
                )
                lines.append(f"     Acción : {rec.accion_recomendada}")
                lines.append(f"     Cálculo: {rec.detalle_activacion}")
                lines.append(f"     Fuente : {rec.fuente_cfe}")
                lines.append("")

        lines.append("")
        lines.append("DATOS POR CONFIRMAR (Hechos marcados como 'Desconocido')")
        lines.append("-" * 82)
        if not cfe.datos_por_confirmar:
            lines.append("  Todos los hechos requeridos fueron confirmados; no hay datos pendientes.")
        else:
            for item in cfe.datos_por_confirmar:
                lines.append(f"  • [{item.regla_id} - {item.equipo_habito}] {item.mensaje}")

        self._set_text_widget(self.txt_cfe_output, "\n".join(lines))

    @staticmethod
    def _set_text_widget(widget: tk.Text, content: str) -> None:
        """Reemplaza el contenido de un widget Text manteniendo modo solo lectura."""
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")
