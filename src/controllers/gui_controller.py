"""Controlador MVC para la interfaz gráfica (Tkinter + Matplotlib).

Consume exclusivamente los artefactos persistidos por la fase CLI
(`artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`),
invoca los motores Sugeno y CFE, y provee datos estructurados a las vistas.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models.cfe_rules_engine import CFEFacts, CFEResult, CFERulesEngine
from src.models.data_manager import DataManager
from src.models.sugeno_engine import SugenoEngine, SugenoResult


@dataclass(frozen=True)
class DiagnosticResponse:
    """Respuesta completa de diagnóstico para un corte en caché + hechos CFE."""

    cut_record: Dict[str, Any]
    sugeno_result: SugenoResult
    cfe_result: CFEResult


@dataclass(frozen=True)
class ControlledCaseSpec:
    """Definición de un caso de prueba controlado (C1–C6) según ERS Sección 5.2."""

    case_id: str
    nombre: str
    descripcion: str
    p10: float
    p50: float
    p90: float
    referencia: Optional[float]
    hechos_cfe: CFEFacts
    salida_esperada: str
    prioridad_esperada: Optional[float]
    categoria_esperada: Optional[str]


@dataclass(frozen=True)
class ControlledCaseEvaluation:
    """Resultado de ejecutar un caso de prueba controlado (C1–C6)."""

    spec: ControlledCaseSpec
    sugeno_result: SugenoResult
    cfe_result: CFEResult
    cumple_esperado: bool
    detalle_verificacion: str


class GUIController:
    """Controlador central de la aplicación gráfica desacoplada de la inferencia Chronos."""

    def __init__(self, project_root: Path) -> None:
        self.project_root: Path = project_root
        self.raw_dir: Path = self.project_root / "data" / "raw"
        self.artifacts_dir: Path = self.project_root / "artifacts"
        self.processed_csv_path: Path = self.artifacts_dir / "historico_procesado.csv"
        self.cache_json_path: Path = self.artifacts_dir / "resultados_cache.json"

        self.data_manager: DataManager = DataManager(
            raw_dir=self.raw_dir,
            artifacts_dir=self.artifacts_dir,
        )
        self.sugeno_engine: SugenoEngine = SugenoEngine()
        self.cfe_engine: CFERulesEngine = CFERulesEngine()

        self._cache_data: Optional[Dict[str, Any]] = None
        self._cut_display_to_key: Dict[str, str] = {}
        self._controlled_specs: List[ControlledCaseSpec] = self._build_controlled_specs()

    def validate_artifacts(self) -> Tuple[bool, str]:
        """Verifica que existan los artefactos requeridos generados por cli_pipeline.py."""
        missing: List[str] = []
        if not self.processed_csv_path.exists():
            missing.append(str(self.processed_csv_path))
        if not self.cache_json_path.exists():
            missing.append(str(self.cache_json_path))

        if missing:
            missing_list: str = "\n".join(f"  - {p}" for p in missing)
            return (
                False,
                "No se encontraron los artefactos requeridos para iniciar la interfaz gráfica:\n"
                f"{missing_list}\n\n"
                "Ejecute primero la fase CLI desde la raíz del proyecto:\n"
                "    python cli_pipeline.py",
            )
        return True, "Artefactos verificados correctamente."

    def load_artifacts(self) -> None:
        """Carga en memoria el caché JSON y el CSV procesado."""
        ok, msg = self.validate_artifacts()
        if not ok:
            raise FileNotFoundError(msg)

        with self.cache_json_path.open("r", encoding="utf-8") as fh:
            self._cache_data = json.load(fh)

        self.data_manager.load_processed_csv()
        self._build_cut_display_index()

    def _require_cache(self) -> Dict[str, Any]:
        """Garantiza que el caché JSON esté cargado."""
        if self._cache_data is None:
            raise RuntimeError("Los artefactos no han sido cargados. Llame a load_artifacts().")
        return self._cache_data

    def _build_cut_display_index(self) -> None:
        """Genera etiquetas legibles para el selector de cortes (destacando H1–H3)."""
        cache: Dict[str, Any] = self._require_cache()
        cortes: Dict[str, Dict[str, Any]] = cache.get("cortes_exploratorios", {})
        self._cut_display_to_key = {}

        for cut_key in sorted(cortes.keys()):
            rec: Dict[str, Any] = cortes[cut_key]
            etiqueta: Optional[str] = rec.get("etiqueta")
            obj_ts: str = str(rec.get("objetivo_timestamp", ""))[:16]
            if etiqueta:
                display: str = f"{cut_key[:16]}  (Obj: {obj_ts})  [{etiqueta}]"
            else:
                display = f"{cut_key[:16]}  (Obj: {obj_ts})"
            self._cut_display_to_key[display] = cut_key

    def get_metadata(self) -> Dict[str, Any]:
        """Devuelve los metadatos de ejecución del último CLI."""
        return dict(self._require_cache().get("metadata", {}))

    def get_validation_report(self) -> Dict[str, Any]:
        """Devuelve el reporte de validación de datos persistido por el CLI."""
        return dict(self._require_cache().get("validacion_datos", {}))

    def get_cut_display_labels(self) -> List[str]:
        """Devuelve la lista ordenada de etiquetas de cortes disponibles en caché."""
        return list(self._cut_display_to_key.keys())

    def resolve_cut_key(self, display_label: str) -> str:
        """Traduce una etiqueta visible del selector a su clave ISO en el caché."""
        if display_label in self._cut_display_to_key:
            return self._cut_display_to_key[display_label]
        return display_label

    def evaluate_cached_cut(
        self,
        display_or_key: str,
        cfe_facts: CFEFacts,
    ) -> DiagnosticResponse:
        """Evalúa en vivo los motores Sugeno y CFE sobre un corte almacenado en caché."""
        cache: Dict[str, Any] = self._require_cache()
        cut_key: str = self.resolve_cut_key(display_or_key)
        cortes: Dict[str, Dict[str, Any]] = cache.get("cortes_exploratorios", {})
        if cut_key not in cortes:
            raise KeyError(f"El corte '{cut_key}' no se encuentra en el caché local.")

        rec: Dict[str, Any] = cortes[cut_key]
        sugeno_res: SugenoResult = self.sugeno_engine.evaluate_from_forecast(
            p10=float(rec["p10"]),
            p50=float(rec["p50"]),
            p90=float(rec["p90"]),
            referencia=rec.get("referencia"),
        )
        cfe_res: CFEResult = self.cfe_engine.evaluate(cfe_facts)
        return DiagnosticResponse(
            cut_record=rec,
            sugeno_result=sugeno_res,
            cfe_result=cfe_res,
        )

    def get_historical_cases(self) -> List[Dict[str, Any]]:
        """Devuelve la lista de resultados históricos H1–H3 almacenados en caché."""
        return list(self._require_cache().get("casos_historicos", []))

    def get_sugeno_curves(
        self,
        max_exceso: float = 110.0,
        max_amplitud: float = 110.0,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
        """Genera las mallas y curvas de pertenencia Sugeno para graficación en vistas."""
        ex_grid: np.ndarray = np.linspace(0.0, max(110.0, max_exceso), 400)
        amp_grid: np.ndarray = np.linspace(0.0, max(110.0, max_amplitud), 400)
        ex_curves: Dict[str, np.ndarray] = self.sugeno_engine.evaluate_exceso_curves(ex_grid)
        amp_curves: Dict[str, np.ndarray] = self.sugeno_engine.evaluate_amplitud_curves(amp_grid)
        return ex_grid, ex_curves, amp_grid, amp_curves

    def get_controlled_case_specs(self) -> List[ControlledCaseSpec]:
        """Devuelve las especificaciones de los casos controlados C1–C6."""
        return list(self._controlled_specs)

    def run_controlled_case(self, case_id: str) -> ControlledCaseEvaluation:
        """Ejecuta un caso controlado específico (C1–C6) y valida contra la ERS."""
        spec_map: Dict[str, ControlledCaseSpec] = {s.case_id: s for s in self._controlled_specs}
        if case_id not in spec_map:
            raise KeyError(f"Caso controlado desconocido: {case_id}")
        spec: ControlledCaseSpec = spec_map[case_id]
        return self._evaluate_controlled_spec(spec)

    def run_all_controlled_cases(self) -> List[ControlledCaseEvaluation]:
        """Ejecuta los 6 casos controlados C1–C6."""
        return [self._evaluate_controlled_spec(spec) for spec in self._controlled_specs]

    @staticmethod
    def parse_temperature_input(
        aa_encendido: str,
        temp_text: str,
        temp_unknown: bool,
    ) -> Optional[float]:
        """Valida y convierte la entrada de temperatura del A/A en la GUI."""
        if aa_encendido != "Sí":
            return None
        if temp_unknown:
            return None

        cleaned: str = temp_text.strip().replace(",", ".")
        if not cleaned or cleaned.lower() in {"desconocido", "none", "n/a", "?"}:
            return None

        try:
            temp_val: float = float(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Temperatura inválida ('{temp_text}'). Ingrese un número en °C "
                "o marque la casilla 'Temperatura desconocida'."
            ) from exc

        if temp_val < 10.0 or temp_val > 40.0:
            raise ValueError(
                f"Temperatura fuera de rango razonable ({temp_val:.1f} °C). "
                "Ingrese un valor entre 10 °C y 40 °C."
            )
        return temp_val

    def _evaluate_controlled_spec(self, spec: ControlledCaseSpec) -> ControlledCaseEvaluation:
        """Evalúa Sugeno + CFE para un caso controlado y verifica cumplimiento exacto."""
        sug_res: SugenoResult = self.sugeno_engine.evaluate_from_forecast(
            p10=spec.p10,
            p50=spec.p50,
            p90=spec.p90,
            referencia=spec.referencia,
        )
        cfe_res: CFEResult = self.cfe_engine.evaluate(spec.hechos_cfe)

        ok: bool = True
        notas: List[str] = []

        if spec.prioridad_esperada is None:
            if sug_res.calculable or sug_res.prioridad is not None:
                ok = False
                notas.append("Se esperaba prioridad sin calcular por referencia nula/cero.")
            else:
                notas.append(
                    f"Referencia nula/cero manejada correctamente; cuantiles visibles "
                    f"({sug_res.p10:.0f}/{sug_res.p50:.0f}/{sug_res.p90:.0f} Wh)."
                )
        else:
            if not sug_res.calculable or sug_res.prioridad is None:
                ok = False
                notas.append("No se pudo calcular la prioridad esperada.")
            else:
                diff: float = abs(sug_res.prioridad - spec.prioridad_esperada)
                if diff > 1e-6 or sug_res.categoria != spec.categoria_esperada:
                    ok = False
                    notas.append(
                        f"Esperado {spec.prioridad_esperada:.2f} ({spec.categoria_esperada}), "
                        f"obtenido {sug_res.prioridad:.2f} ({sug_res.categoria})."
                    )
                else:
                    notas.append(
                        f"Prioridad exacta: {sug_res.prioridad:.2f} ({sug_res.categoria})."
                    )

        # Validaciones específicas de reglas CFE / traslape según ERS
        active_ids: List[str] = [r.regla_id for r in cfe_res.recomendaciones_activas]
        pending_ids: List[str] = [c.regla_id for c in cfe_res.datos_por_confirmar]

        if spec.case_id == "C1":
            if active_ids:
                ok = False
                notas.append(f"Se esperaban 0 alertas CFE, pero se activaron: {active_ids}.")
            else:
                notas.append("Sin alertas CFE (esperado).")
        elif spec.case_id == "C2":
            if active_ids != ["CFE-03", "CFE-01"]:
                ok = False
                notas.append(f"Orden CFE esperado ['CFE-03', 'CFE-01'], obtenido {active_ids}.")
            else:
                notas.append("Orden CFE verificado: CFE-03 (μ=1.0) > CFE-01 (μ=0.5).")
        elif spec.case_id == "C3":
            if active_ids != ["CFE-02"]:
                ok = False
                notas.append(f"CFE esperado ['CFE-02'], obtenido {active_ids}.")
            else:
                notas.append("CFE-02 activada correctamente (μ=1.0).")
        elif spec.case_id == "C4":
            if "CFE-01" in active_ids or "CFE-01" not in pending_ids or active_ids != ["CFE-03"]:
                ok = False
                notas.append("Fallo en manejo de dato desconocido para CFE-01.")
            else:
                notas.append(
                    "CFE-01 no dispara y solicita confirmar temperatura del A/A; CFE-03 activa (μ=1.0)."
                )
        elif spec.case_id == "C6":
            rule_weights: Dict[str, float] = {
                r.regla_id: round(r.peso_w, 4) for r in sug_res.reglas_activadas
            }
            expected_weights: Dict[str, float] = {
                "R1": 0.4,
                "R2": 0.2,
                "R4": 0.2,
                "R5": 0.2,
            }
            if rule_weights != expected_weights:
                ok = False
                notas.append(f"Pesos de traslape esperados {expected_weights}, obtenidos {rule_weights}.")
            else:
                notas.append("Traslape exacto de 4 reglas: R1=0.40, R2=0.20, R4=0.20, R5=0.20.")

        return ControlledCaseEvaluation(
            spec=spec,
            sugeno_result=sug_res,
            cfe_result=cfe_res,
            cumple_esperado=ok,
            detalle_verificacion=" ".join(notas),
        )

    @staticmethod
    def _build_controlled_specs() -> List[ControlledCaseSpec]:
        """Construye los 6 casos controlados C1–C6 definidos en la Sección 5.2 de ERS.md."""
        return [
            ControlledCaseSpec(
                case_id="C1",
                nombre="C1. Consumo habitual",
                descripcion="Pronóstico central igual a la referencia (Exceso 0%, Amplitud 60%), sin hábitos de desperdicio.",
                p10=56.0,
                p50=80.0,
                p90=104.0,
                referencia=80.0,
                hechos_cfe=CFEFacts(
                    aa_encendido="No",
                    aa_temp_c=None,
                    luces_encendidas="No",
                    habitacion_vacia="No",
                    electronicos_standby="No",
                    plancha_horario_pico="No",
                ),
                salida_esperada="R2 (w=1.0, z=20) → Prioridad 20.00 (Baja). Sin alertas CFE.",
                prioridad_esperada=20.00,
                categoria_esperada="Baja",
            ),
            ControlledCaseSpec(
                case_id="C2",
                nombre="C2. Exceso moderado",
                descripcion="Exceso 50% y Amplitud 60%, con A/A encendido a 21.0 °C y electrónicos en stand-by.",
                p10=96.0,
                p50=120.0,
                p90=144.0,
                referencia=80.0,
                hechos_cfe=CFEFacts(
                    aa_encendido="Sí",
                    aa_temp_c=21.0,
                    luces_encendidas="No",
                    habitacion_vacia="No",
                    electronicos_standby="Sí",
                    plancha_horario_pico="No",
                ),
                salida_esperada="R5 (w=0.8, z=55) → Prioridad 55.00 (Media). Activa CFE-03 (μ=1.0) y CFE-01 (μ=0.5).",
                prioridad_esperada=55.00,
                categoria_esperada="Media",
            ),
            ControlledCaseSpec(
                case_id="C3",
                nombre="C3. Exceso y banda amplia",
                descripcion="Exceso 80% y Amplitud 100%, con luces encendidas en habitación vacía.",
                p10=96.0,
                p50=144.0,
                p90=176.0,
                referencia=80.0,
                hechos_cfe=CFEFacts(
                    aa_encendido="No",
                    aa_temp_c=None,
                    luces_encendidas="Sí",
                    habitacion_vacia="Sí",
                    electronicos_standby="No",
                    plancha_horario_pico="No",
                ),
                salida_esperada="R9 (w=1.0, z=100) → Prioridad 100.00 (Alta). Activa CFE-02 (μ=1.0).",
                prioridad_esperada=100.00,
                categoria_esperada="Alta",
            ),
            ControlledCaseSpec(
                case_id="C4",
                nombre="C4. Dato desconocido",
                descripcion="Mismo escenario energético que C2, pero con temperatura del A/A marcada como 'Desconocido'.",
                p10=96.0,
                p50=120.0,
                p90=144.0,
                referencia=80.0,
                hechos_cfe=CFEFacts(
                    aa_encendido="Sí",
                    aa_temp_c=None,
                    luces_encendidas="No",
                    habitacion_vacia="No",
                    electronicos_standby="Sí",
                    plancha_horario_pico="No",
                ),
                salida_esperada="Prioridad 55.00 (Media) idéntica a C2; CFE-01 no dispara y solicita confirmar temperatura del A/A.",
                prioridad_esperada=55.00,
                categoria_esperada="Media",
            ),
            ControlledCaseSpec(
                case_id="C5",
                nombre="C5. Sin referencia",
                descripcion="Escenario sin referencia habitual (None / 0) para verificar manejo seguro sin abortar.",
                p10=96.0,
                p50=120.0,
                p90=144.0,
                referencia=None,
                hechos_cfe=CFEFacts(
                    aa_encendido="No",
                    aa_temp_c=None,
                    luces_encendidas="No",
                    habitacion_vacia="No",
                    electronicos_standby="No",
                    plancha_horario_pico="No",
                ),
                salida_esperada="Muestra P10=96, P50=120, P90=144 Wh e indica que falta referencia para calcular prioridad.",
                prioridad_esperada=None,
                categoria_esperada=None,
            ),
            ControlledCaseSpec(
                case_id="C6",
                nombre="C6. Traslape (Manual)",
                descripcion="Exceso 25% y Amplitud 40% en zona de traslape simultáneo de 4 reglas Sugeno (R1, R2, R4, R5).",
                p10=72.0,
                p50=100.0,
                p90=104.0,
                referencia=80.0,
                hechos_cfe=CFEFacts(
                    aa_encendido="No",
                    aa_temp_c=None,
                    luces_encendidas="No",
                    habitacion_vacia="No",
                    electronicos_standby="No",
                    plancha_horario_pico="No",
                ),
                salida_esperada="Activa 4 reglas (R1: 0.40, R2: 0.20, R4: 0.20, R5: 0.20) → Prioridad 28.00 (Baja).",
                prioridad_esperada=28.00,
                categoria_esperada="Baja",
            ),
        ]
