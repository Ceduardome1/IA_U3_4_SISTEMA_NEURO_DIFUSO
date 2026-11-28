"""Controlador MVC de la fase CLI (adquisición, inferencia batch y persistencia)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.data_manager import CutWindow, DataManager, DataValidationReport
from src.models.forecaster_chronos import ForecastQuantiles, ForecasterChronos
from src.models.sugeno_engine import SugenoEngine, SugenoResult
from src.views.cli_view import CLIView


HISTORICAL_CASES: Tuple[Tuple[str, str, str], ...] = (
    ("H1", "H1. Mañana", "2016-02-15 06:50:00"),
    ("H2", "H2. Mediodía", "2016-03-15 13:50:00"),
    ("H3", "H3. Tarde", "2016-04-15 18:40:00"),
)


class CLIController:
    """Orquesta descarga, limpieza, pronósticos Chronos-Bolt Tiny y guardado en artifacts/."""

    def __init__(self, project_root: Path) -> None:
        self.project_root: Path = project_root
        self.raw_dir: Path = self.project_root / "data" / "raw"
        self.artifacts_dir: Path = self.project_root / "artifacts"
        self.cache_json_path: Path = self.artifacts_dir / "resultados_cache.json"

        self.data_manager: DataManager = DataManager(
            raw_dir=self.raw_dir,
            artifacts_dir=self.artifacts_dir,
        )
        self.forecaster: ForecasterChronos = ForecasterChronos()
        self.sugeno_engine: SugenoEngine = SugenoEngine()
        self.view: CLIView = CLIView()

    def run_full_pipeline(
        self,
        force: bool = False,
        step_hours: int = 6,
    ) -> Dict[str, Any]:
        """Ejecuta el pipeline completo: datos, modelo, H1–H3, cortes exploratorios y caché."""
        self.view.show_banner()
        total_steps: int = 5

        # Paso 1: Descarga y validación de datos
        self.view.show_step(
            1,
            total_steps,
            "Descargando y validando dataset Smart Home Appliance Energy Prediction (split='train')...",
        )
        _, validation_report = self.data_manager.load_and_prepare(force_download=force)
        self.view.show_validation_report(validation_report)

        # Paso 2: Carga de amazon/chronos-bolt-tiny
        self.view.show_step(
            2,
            total_steps,
            f"Configurando y cargando modelo '{self.forecaster.model_id}' en dispositivo '{self.forecaster.device}'...",
        )
        self.forecaster.load_model()
        self.view.show_info("Modelo Chronos-Bolt Tiny cargado y listo para inferencia.")

        # Paso 3: Extracción y pronóstico de casos históricos obligatorios H1–H3
        self.view.show_step(
            3,
            total_steps,
            "Ejecutando pronósticos probabilísticos para casos históricos obligatorios (H1–H3)...",
        )
        historical_records: List[Dict[str, Any]] = self._process_historical_cases()
        self.view.show_historical_summary(historical_records)

        # Paso 4: Selección y pronóstico batch de cortes exploratorios
        self.view.show_step(
            4,
            total_steps,
            f"Seleccionando y pronosticando cortes exploratorios válidos (cada {step_hours} h)...",
        )
        exploratory_map: Dict[str, Dict[str, Any]] = self._process_exploratory_cuts(
            step_hours=step_hours,
            historical_records=historical_records,
        )
        self.view.show_info(
            f"Se generaron {len(exploratory_map)} cortes válidos en caché para exploración offline."
        )

        # Paso 5: Persistencia en artifacts/resultados_cache.json
        self.view.show_step(5, total_steps, "Persistiendo resultados en artifacts/resultados_cache.json...")
        payload: Dict[str, Any] = self._build_cache_payload(
            validation_report=validation_report,
            historical_records=historical_records,
            exploratory_map=exploratory_map,
            step_hours=step_hours,
        )
        self._save_cache(payload)

        self.view.show_completion(
            csv_path=str(self.data_manager.processed_csv_path),
            json_path=str(self.cache_json_path),
            total_exploratory=len(exploratory_map),
        )
        return payload

    def add_single_cut(self, cut_str: str, force: bool = False) -> Optional[Dict[str, Any]]:
        """Agrega o actualiza un corte específico (--corte 'YYYY-MM-DD HH:MM') en el caché."""
        self.view.show_banner()

        if force or not self.cache_json_path.exists() or not self.data_manager.processed_csv_path.exists():
            self.view.show_info(
                "No existen artefactos previos o se solicitó --force; ejecutando pipeline base primero..."
            )
            self.run_full_pipeline(force=force)
        else:
            self.data_manager.load_processed_csv()

        try:
            requested_ts: pd.Timestamp = pd.to_datetime(cut_str)
        except Exception as exc:
            self.view.show_error(
                f"Formato de fecha inválido para --corte ('{cut_str}'). "
                "Use el formato 'YYYY-MM-DD HH:MM' (ej. '2016-03-01 18:50')."
            )
            raise ValueError(f"Fecha inválida: {cut_str}") from exc

        cut_window: CutWindow = self.data_manager.extract_cut(
            requested_cut_ts=requested_ts,
            allow_shift_to_next_valid=False,
            require_target_real=False,
        )
        if not cut_window.valido or cut_window.contexto_144 is None:
            self.view.show_warning(
                cut_window.motivo_invalidez
                or "Historial insuficiente para calcular pronóstico/referencia."
            )
            return None

        self.view.show_info(
            f"Ejecutando inferencia con '{self.forecaster.model_id}' para corte {cut_window.corte_usado}..."
        )
        self.forecaster.load_model()
        quantiles: ForecastQuantiles = self.forecaster.predict_single(cut_window.contexto_144)
        record: Dict[str, Any] = self._assemble_cut_record(
            cut=cut_window,
            quantiles=quantiles,
            caso_id=None,
            etiqueta=None,
        )

        # Actualizar JSON preservando el resto del caché
        cache_data: Dict[str, Any] = self._load_existing_cache()
        cortes_dict: Dict[str, Dict[str, Any]] = cache_data.get("cortes_exploratorios", {})
        assert cut_window.corte_usado is not None
        cortes_dict[cut_window.corte_usado] = record

        # Mantener diccionario ordenado cronológicamente
        sorted_cortes: Dict[str, Dict[str, Any]] = {
            k: cortes_dict[k] for k in sorted(cortes_dict.keys())
        }
        cache_data["cortes_exploratorios"] = sorted_cortes
        cache_data["metadata"]["total_cortes_exploratorios"] = len(sorted_cortes)
        cache_data["metadata"]["ultima_actualizacion"] = datetime.now().isoformat(timespec="seconds")

        self._save_cache(cache_data)
        self.view.show_custom_cut_result(record)
        self.view.show_info(f"Caché actualizado en: {self.cache_json_path}")
        return record

    def _process_historical_cases(self) -> List[Dict[str, Any]]:
        """Extrae, pronostica y evalúa los 3 casos históricos obligatorios H1–H3."""
        extracted_cases: List[Tuple[str, str, CutWindow]] = []
        contexts: List[np.ndarray] = []

        for caso_id, etiqueta, ts_str in HISTORICAL_CASES:
            req_ts: pd.Timestamp = pd.to_datetime(ts_str)
            window: CutWindow = self.data_manager.extract_cut(
                requested_cut_ts=req_ts,
                allow_shift_to_next_valid=True,
                require_target_real=True,
            )
            if not window.valido or window.contexto_144 is None:
                raise RuntimeError(
                    f"No fue posible extraer el caso histórico {caso_id} ({ts_str}): "
                    f"{window.motivo_invalidez}"
                )
            if window.desplazado and window.nota_desplazamiento:
                self.view.show_warning(f"{caso_id}: {window.nota_desplazamiento}")

            extracted_cases.append((caso_id, etiqueta, window))
            contexts.append(window.contexto_144)

        predictions: List[ForecastQuantiles] = self.forecaster.predict_batch(contexts, batch_size=8)

        records: List[Dict[str, Any]] = []
        for (caso_id, etiqueta, window), quantiles in zip(extracted_cases, predictions):
            records.append(
                self._assemble_cut_record(
                    cut=window,
                    quantiles=quantiles,
                    caso_id=caso_id,
                    etiqueta=etiqueta,
                )
            )
        return records

    def _process_exploratory_cuts(
        self,
        step_hours: int,
        historical_records: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Genera pronósticos en lote para los cortes exploratorios e incluye H1–H3."""
        exploratory_windows: List[CutWindow] = self.data_manager.select_exploratory_cuts(
            step_hours=step_hours
        )
        historical_by_cut: Dict[str, Dict[str, Any]] = {
            rec["corte_usado"]: rec for rec in historical_records
        }

        # Evitar duplicar inferencia en cortes que ya coinciden exactamente con H1–H3
        pending_windows: List[CutWindow] = [
            w
            for w in exploratory_windows
            if w.corte_usado is not None
            and w.contexto_144 is not None
            and w.corte_usado not in historical_by_cut
        ]

        contexts: List[np.ndarray] = [
            w.contexto_144 for w in pending_windows if w.contexto_144 is not None
        ]
        self.view.show_info(
            f"Ejecutando inferencia batch sobre {len(contexts)} cortes exploratorios..."
        )
        predictions: List[ForecastQuantiles] = self.forecaster.predict_batch(
            contexts, batch_size=32
        )

        all_cuts: Dict[str, Dict[str, Any]] = {}
        for cut_key, hist_rec in historical_by_cut.items():
            all_cuts[cut_key] = dict(hist_rec)

        for window, quantiles in zip(pending_windows, predictions):
            assert window.corte_usado is not None
            all_cuts[window.corte_usado] = self._assemble_cut_record(
                cut=window,
                quantiles=quantiles,
                caso_id=None,
                etiqueta=None,
            )

        return {k: all_cuts[k] for k in sorted(all_cuts.keys())}

    def _assemble_cut_record(
        self,
        cut: CutWindow,
        quantiles: ForecastQuantiles,
        caso_id: Optional[str],
        etiqueta: Optional[str],
    ) -> Dict[str, Any]:
        """Combina cuantiles Chronos, referencia, evaluación post-diagnóstico y salida Sugeno."""
        sugeno_res: SugenoResult = self.sugeno_engine.evaluate_from_forecast(
            p10=quantiles.p10,
            p50=quantiles.p50,
            p90=quantiles.p90,
            referencia=cut.referencia_14d,
        )

        ae_chronos: Optional[float] = None
        ae_base: Optional[float] = None
        mejora_vs_persistencia: Optional[float] = None

        if cut.lectura_real_objetivo is not None and cut.ultima_lectura_t is not None:
            ae_chronos = round(abs(quantiles.p50 - cut.lectura_real_objetivo), 4)
            ae_base = round(abs(cut.ultima_lectura_t - cut.lectura_real_objetivo), 4)
            mejora_vs_persistencia = round(ae_base - ae_chronos, 4)

        return {
            "caso_id": caso_id,
            "etiqueta": etiqueta,
            "corte_solicitado": cut.corte_solicitado,
            "corte_usado": cut.corte_usado,
            "objetivo_timestamp": cut.objetivo_timestamp,
            "desplazado": cut.desplazado,
            "nota_desplazamiento": cut.nota_desplazamiento,
            "p10": round(quantiles.p10, 4),
            "p50": round(quantiles.p50, 4),
            "p90": round(quantiles.p90, 4),
            "referencia": round(cut.referencia_14d, 4) if cut.referencia_14d is not None else None,
            "ultima_lectura_t": round(cut.ultima_lectura_t, 4)
            if cut.ultima_lectura_t is not None
            else None,
            "lectura_real_objetivo": round(cut.lectura_real_objetivo, 4)
            if cut.lectura_real_objetivo is not None
            else None,
            "ae_chronos": ae_chronos,
            "ae_base": ae_base,
            "mejora_vs_persistencia": mejora_vs_persistencia,
            "sugeno": sugeno_res.to_dict(),
        }

    def _build_cache_payload(
        self,
        validation_report: DataValidationReport,
        historical_records: List[Dict[str, Any]],
        exploratory_map: Dict[str, Dict[str, Any]],
        step_hours: int,
    ) -> Dict[str, Any]:
        """Construye la estructura raíz de artifacts/resultados_cache.json."""
        now_iso: str = datetime.now().isoformat(timespec="seconds")
        return {
            "metadata": {
                "proyecto": (
                    "Diagnóstico del Consumo Eléctrico Residencial "
                    "con Lógica Difusa y Pronóstico Probabilístico"
                ),
                "modelo": self.forecaster.model_id,
                "dataset": validation_report.fuente_datos,
                "generado_en": now_iso,
                "ultima_actualizacion": now_iso,
                "step_hours": step_hours,
                "total_cortes_exploratorios": len(exploratory_map),
            },
            "validacion_datos": validation_report.to_dict(),
            "casos_historicos": historical_records,
            "cortes_exploratorios": exploratory_map,
        }

    def _save_cache(self, payload: Dict[str, Any]) -> None:
        """Persiste el diccionario de caché en disco en formato UTF-8 legible."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with self.cache_json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    def _load_existing_cache(self) -> Dict[str, Any]:
        """Carga el archivo JSON existente en artifacts/resultados_cache.json."""
        with self.cache_json_path.open("r", encoding="utf-8") as fh:
            data: Dict[str, Any] = json.load(fh)
        return data
