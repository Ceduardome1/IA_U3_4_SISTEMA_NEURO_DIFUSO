"""Gestión de datos temporales: descarga, limpieza, validación y referencia de 14 días.

Consume la partición `train` del dataset *Smart Home Appliance Energy Prediction*
(`hoangbang/smart-home-energy-prediction`) en Hugging Face, valida la continuidad
estricta de 10 minutos (600 s), extrae ventanas de contexto de 144 lecturas (24 h)
y calcula el consumo habitual como la mediana de los 14 días naturales previos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DATASET_REPO_ID: str = "hoangbang/smart-home-energy-prediction"
DATASET_SPLIT: str = "train"
STEP_SECONDS: int = 600  # 10 minutos
CONTEXT_LENGTH: int = 144  # 24 horas en bloques de 10 minutos
REFERENCE_DAYS: int = 14  # 14 días naturales anteriores


@dataclass(frozen=True)
class DataValidationReport:
    """Resumen de integridad, nulos y continuidad cronológica de la serie."""

    fuente_datos: str
    total_registros_crudos: int
    nulos_date: int
    nulos_appliances: int
    duplicados_date: int
    registros_validos: int
    fecha_inicio: str
    fecha_fin: str
    brechas_continuidad: int
    detalle_brechas: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el reporte de validación a diccionario."""
        return {
            "fuente_datos": self.fuente_datos,
            "total_registros_crudos": self.total_registros_crudos,
            "nulos_date": self.nulos_date,
            "nulos_appliances": self.nulos_appliances,
            "duplicados_date": self.duplicados_date,
            "registros_validos": self.registros_validos,
            "fecha_inicio": self.fecha_inicio,
            "fecha_fin": self.fecha_fin,
            "brechas_continuidad": self.brechas_continuidad,
            "detalle_brechas": self.detalle_brechas,
        }


@dataclass(frozen=True)
class CutWindow:
    """Ventana validada para pronosticar t + 10 min a partir de un corte t."""

    valido: bool
    corte_solicitado: str
    corte_usado: Optional[str]
    objetivo_timestamp: Optional[str]
    desplazado: bool
    nota_desplazamiento: Optional[str]
    contexto_144: Optional[np.ndarray]
    ultima_lectura_t: Optional[float]
    lectura_real_objetivo: Optional[float]
    referencia_14d: Optional[float]
    muestras_14d: List[float] = field(default_factory=list)
    motivo_invalidez: Optional[str] = None


class DataManager:
    """Administra adquisición, limpieza, validación y extracción de cortes temporales."""

    def __init__(
        self,
        raw_dir: Path,
        artifacts_dir: Path,
        dataset_repo_id: str = DATASET_REPO_ID,
    ) -> None:
        self.raw_dir: Path = raw_dir
        self.artifacts_dir: Path = artifacts_dir
        self.dataset_repo_id: str = dataset_repo_id
        self.raw_file_path: Path = self.raw_dir / "smart_home_train_raw.parquet"
        self.processed_csv_path: Path = self.artifacts_dir / "historico_procesado.csv"

        self._df: Optional[pd.DataFrame] = None
        self._series_by_ts: Dict[pd.Timestamp, float] = {}
        self._index_by_ts: Dict[pd.Timestamp, int] = {}
        self._validation_report: Optional[DataValidationReport] = None

    @property
    def dataframe(self) -> pd.DataFrame:
        """Devuelve el DataFrame procesado en memoria."""
        if self._df is None:
            raise RuntimeError("No hay datos cargados. Ejecute load_and_prepare() primero.")
        return self._df

    @property
    def validation_report(self) -> DataValidationReport:
        """Devuelve el reporte de validación generado tras la limpieza."""
        if self._validation_report is None:
            raise RuntimeError("No existe reporte de validación todavía.")
        return self._validation_report

    def download_raw_dataset(self, force: bool = False) -> Path:
        """Descarga la partición train de Hugging Face a data/raw/ si no existe localmente."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if self.raw_file_path.exists() and not force:
            return self.raw_file_path

        try:
            from datasets import load_dataset

            dataset = load_dataset(self.dataset_repo_id, split=DATASET_SPLIT)
            raw_df: pd.DataFrame = dataset.to_pandas()
            raw_df.to_parquet(self.raw_file_path, index=False)
            return self.raw_file_path
        except Exception as primary_exc:
            # Fallback directo al archivo parquet en Hugging Face Hub
            try:
                from huggingface_hub import hf_hub_download

                downloaded_path: str = hf_hub_download(
                    repo_id=self.dataset_repo_id,
                    filename="data/train.parquet",
                    repo_type="dataset",
                )
                raw_df = pd.read_parquet(downloaded_path)
                raw_df.to_parquet(self.raw_file_path, index=False)
                return self.raw_file_path
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"No se pudo descargar el dataset '{self.dataset_repo_id}' (split='{DATASET_SPLIT}') "
                    f"ni localizar una copia local en '{self.raw_file_path}'. "
                    f"Verifique su conexión a Internet o la caché de Hugging Face.\n"
                    f"Error primario: {primary_exc}\nError alternativo: {fallback_exc}"
                ) from fallback_exc

    def load_and_prepare(self, force_download: bool = False) -> Tuple[pd.DataFrame, DataValidationReport]:
        """Carga el dataset crudo, valida nulos/continuidad, calcula referencias y guarda CSV."""
        raw_path: Path = self.download_raw_dataset(force=force_download)
        raw_df: pd.DataFrame = pd.read_parquet(raw_path)

        if "date" not in raw_df.columns or "Appliances" not in raw_df.columns:
            raise ValueError(
                f"El dataset debe contener las columnas 'date' y 'Appliances'. "
                f"Columnas encontradas: {list(raw_df.columns)}"
            )

        total_crudos: int = int(len(raw_df))
        work_df: pd.DataFrame = raw_df[["date", "Appliances"]].copy()

        # Conversión estricta y conteo de nulos/NaN
        work_df["date"] = pd.to_datetime(work_df["date"], errors="coerce")
        work_df["Appliances"] = pd.to_numeric(work_df["Appliances"], errors="coerce")

        nulos_date: int = int(work_df["date"].isna().sum())
        nulos_appliances: int = int(work_df["Appliances"].isna().sum())

        # Eliminar registros con date o Appliances nulos tras registrarlos
        clean_df: pd.DataFrame = work_df.dropna(subset=["date", "Appliances"]).copy()
        clean_df = clean_df.sort_values("date").reset_index(drop=True)

        duplicados_date: int = int(clean_df["date"].duplicated(keep="first").sum())
        if duplicados_date > 0:
            clean_df = clean_df.drop_duplicates(subset=["date"], keep="first").reset_index(drop=True)

        # Validación de continuidad estricta de 10 minutos (600 segundos)
        deltas: pd.Series = clean_df["date"].diff().dt.total_seconds()
        clean_df["delta_seg"] = deltas.fillna(float(STEP_SECONDS)).astype(float)
        clean_df["continuidad_ok"] = clean_df["delta_seg"] == float(STEP_SECONDS)
        if len(clean_df) > 0:
            clean_df.loc[0, "continuidad_ok"] = True

        gap_rows: pd.DataFrame = clean_df.iloc[1:][clean_df.iloc[1:]["delta_seg"] != float(STEP_SECONDS)]
        detalle_brechas: List[Dict[str, Any]] = []
        for idx, row in gap_rows.head(20).iterrows():
            prev_ts: pd.Timestamp = clean_df.loc[int(idx) - 1, "date"]
            curr_ts: pd.Timestamp = row["date"]
            detalle_brechas.append(
                {
                    "desde": prev_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "hasta": curr_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "delta_seg": float(row["delta_seg"]),
                }
            )

        # Construcción de índices rápidos para búsqueda O(1)
        self._build_lookup_indices(clean_df)

        # Precomputar la referencia habitual de 14 días para cada registro considerado como objetivo
        refs: List[float] = []
        counts_14d: List[int] = []
        for ts in clean_df["date"]:
            ref_val, samples = self._compute_reference_for_target(ts)
            refs.append(ref_val if ref_val is not None else np.nan)
            counts_14d.append(len(samples))

        clean_df["referencia_14d"] = refs
        clean_df["muestras_14d"] = counts_14d

        self._df = clean_df
        self._validation_report = DataValidationReport(
            fuente_datos=f"{self.dataset_repo_id} (split={DATASET_SPLIT})",
            total_registros_crudos=total_crudos,
            nulos_date=nulos_date,
            nulos_appliances=nulos_appliances,
            duplicados_date=duplicados_date,
            registros_validos=int(len(clean_df)),
            fecha_inicio=clean_df["date"].iloc[0].strftime("%Y-%m-%d %H:%M:%S")
            if len(clean_df) > 0
            else "",
            fecha_fin=clean_df["date"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S")
            if len(clean_df) > 0
            else "",
            brechas_continuidad=int(len(gap_rows)),
            detalle_brechas=detalle_brechas,
        )

        # Persistir serie limpia y referencias en artifacts/historico_procesado.csv
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        export_df: pd.DataFrame = clean_df.copy()
        export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
        export_df.to_csv(self.processed_csv_path, index=False)

        return clean_df, self._validation_report

    def load_processed_csv(self) -> pd.DataFrame:
        """Carga exclusivamente el archivo persistido artifacts/historico_procesado.csv (para GUI)."""
        if not self.processed_csv_path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo procesado '{self.processed_csv_path}'. "
                "Ejecute primero: python cli_pipeline.py"
            )
        df: pd.DataFrame = pd.read_csv(self.processed_csv_path)
        df["date"] = pd.to_datetime(df["date"])
        df["Appliances"] = pd.to_numeric(df["Appliances"], errors="coerce")
        if "referencia_14d" in df.columns:
            df["referencia_14d"] = pd.to_numeric(df["referencia_14d"], errors="coerce")
        self._df = df
        self._build_lookup_indices(df)
        return df

    def _build_lookup_indices(self, df: pd.DataFrame) -> None:
        """Construye mapas timestamp -> valor y timestamp -> posición entera."""
        self._series_by_ts = {
            ts: float(val) for ts, val in zip(df["date"].tolist(), df["Appliances"].tolist())
        }
        self._index_by_ts = {ts: idx for idx, ts in enumerate(df["date"].tolist())}

    def _compute_reference_for_target(
        self, target_ts: pd.Timestamp
    ) -> Tuple[Optional[float], List[float]]:
        """Calcula la mediana de las 14 lecturas reales en los 14 días naturales previos a target_ts."""
        samples: List[float] = []
        for day_offset in range(1, REFERENCE_DAYS + 1):
            past_ts: pd.Timestamp = target_ts - pd.Timedelta(days=day_offset)
            val: Optional[float] = self._series_by_ts.get(past_ts)
            if val is not None and not np.isnan(val):
                samples.append(val)

        if len(samples) < REFERENCE_DAYS:
            return None, samples
        return float(np.median(np.asarray(samples, dtype=np.float64))), samples

    def _has_continuous_144_context(self, cut_ts: pd.Timestamp) -> Tuple[bool, Optional[np.ndarray]]:
        """Verifica si existen exactamente 144 lecturas continuas cada 10 min terminando en cut_ts."""
        idx: Optional[int] = self._index_by_ts.get(cut_ts)
        if idx is None or idx < (CONTEXT_LENGTH - 1):
            return False, None

        df: pd.DataFrame = self.dataframe
        start_idx: int = idx - CONTEXT_LENGTH + 1
        window_df: pd.DataFrame = df.iloc[start_idx : idx + 1]
        if len(window_df) != CONTEXT_LENGTH:
            return False, None

        # Comprobar continuidad estricta de 600 s entre las 144 lecturas consecutivas
        expected_start: pd.Timestamp = cut_ts - pd.Timedelta(minutes=10 * (CONTEXT_LENGTH - 1))
        if window_df["date"].iloc[0] != expected_start:
            return False, None

        diffs: np.ndarray = window_df["date"].diff().dropna().dt.total_seconds().to_numpy()
        if not np.all(diffs == float(STEP_SECONDS)):
            return False, None

        values: np.ndarray = window_df["Appliances"].to_numpy(dtype=np.float64)
        if np.any(np.isnan(values)):
            return False, None

        return True, values

    def extract_cut(
        self,
        requested_cut_ts: pd.Timestamp,
        allow_shift_to_next_valid: bool = False,
        require_target_real: bool = True,
    ) -> CutWindow:
        """Extrae contexto de 144 lecturas y referencia de 14 días para un corte dado.

        Si `allow_shift_to_next_valid=True` y el corte solicitado no cumple continuidad
        o historial de 14 días, avanza al siguiente corte válido y documenta el desplazamiento.
        """
        df: pd.DataFrame = self.dataframe
        req_str: str = requested_cut_ts.strftime("%Y-%m-%d %H:%M:%S")

        def evaluate_candidate(cand_ts: pd.Timestamp) -> Tuple[bool, Optional[CutWindow], str]:
            ctx_ok, ctx_vals = self._has_continuous_144_context(cand_ts)
            if not ctx_ok or ctx_vals is None:
                return (
                    False,
                    None,
                    "Historial insuficiente para calcular pronóstico/referencia "
                    "(faltan 144 lecturas consecutivas de 10 min previas al corte).",
                )

            target_ts: pd.Timestamp = cand_ts + pd.Timedelta(minutes=10)
            target_real: Optional[float] = self._series_by_ts.get(target_ts)
            if require_target_real and (target_real is None or np.isnan(target_real)):
                return (
                    False,
                    None,
                    "Historial insuficiente para calcular pronóstico/referencia "
                    "(no existe lectura real objetivo en t + 10 min).",
                )

            ref_val, samples_14d = self._compute_reference_for_target(target_ts)
            if ref_val is None:
                return (
                    False,
                    None,
                    "Historial insuficiente para calcular pronóstico/referencia "
                    f"(solo se hallaron {len(samples_14d)}/{REFERENCE_DAYS} muestras en los 14 días previos).",
                )

            shifted: bool = cand_ts != requested_cut_ts
            nota: Optional[str] = None
            if shifted:
                nota = (
                    f"Corte solicitado ({req_str}) sin historial/continuidad suficiente; "
                    f"desplazado al siguiente corte válido ({cand_ts.strftime('%Y-%m-%d %H:%M:%S')})."
                )

            return (
                True,
                CutWindow(
                    valido=True,
                    corte_solicitado=req_str,
                    corte_usado=cand_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    objetivo_timestamp=target_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    desplazado=shifted,
                    nota_desplazamiento=nota,
                    contexto_144=ctx_vals,
                    ultima_lectura_t=float(ctx_vals[-1]),
                    lectura_real_objetivo=float(target_real) if target_real is not None else None,
                    referencia_14d=ref_val,
                    muestras_14d=samples_14d,
                    motivo_invalidez=None,
                ),
                "",
            )

        ok, window, reason = evaluate_candidate(requested_cut_ts)
        if ok and window is not None:
            return window

        if not allow_shift_to_next_valid:
            return CutWindow(
                valido=False,
                corte_solicitado=req_str,
                corte_usado=None,
                objetivo_timestamp=None,
                desplazado=False,
                nota_desplazamiento=None,
                contexto_144=None,
                ultima_lectura_t=None,
                lectura_real_objetivo=None,
                referencia_14d=None,
                muestras_14d=[],
                motivo_invalidez=reason,
            )

        # Buscar el siguiente timestamp válido posterior a requested_cut_ts
        later_timestamps: pd.Series = df.loc[df["date"] > requested_cut_ts, "date"]
        for cand_ts in later_timestamps:
            cand_ok, cand_window, _ = evaluate_candidate(cand_ts)
            if cand_ok and cand_window is not None:
                return cand_window

        return CutWindow(
            valido=False,
            corte_solicitado=req_str,
            corte_usado=None,
            objetivo_timestamp=None,
            desplazado=False,
            nota_desplazamiento=None,
            contexto_144=None,
            ultima_lectura_t=None,
            lectura_real_objetivo=None,
            referencia_14d=None,
            muestras_14d=[],
            motivo_invalidez=(
                "Historial insuficiente para calcular pronóstico/referencia "
                "(no se encontró ningún corte válido posterior en el dataset)."
            ),
        )

    def select_exploratory_cuts(self, step_hours: int = 6) -> List[CutWindow]:
        """Selecciona cortes válidos distribuidos cada `step_hours` horas a lo largo del dataset."""
        df: pd.DataFrame = self.dataframe
        step_rows: int = max(1, int(step_hours * 6))  # 6 lecturas de 10 min por hora
        valid_cuts: List[CutWindow] = []

        # Recorrer índices dejando margen inicial de 14 días y 1 lectura objetivo al final
        timestamps: List[pd.Timestamp] = df["date"].tolist()
        last_selected_ts: Optional[pd.Timestamp] = None
        min_gap: pd.Timedelta = pd.Timedelta(hours=step_hours)

        for idx in range(CONTEXT_LENGTH - 1, len(timestamps) - 1):
            ts: pd.Timestamp = timestamps[idx]
            if last_selected_ts is not None and (ts - last_selected_ts) < min_gap:
                continue
            # Preferir horas redondas con minuto :50 para alinear con objetivos :00 (o cualquier minuto válido)
            if last_selected_ts is None and ts.minute != 50 and idx % step_rows != 0:
                continue
            cut: CutWindow = self.extract_cut(
                ts, allow_shift_to_next_valid=False, require_target_real=True
            )
            if cut.valido:
                valid_cuts.append(cut)
                last_selected_ts = ts

        return valid_cuts

    def get_context_history_for_cut(
        self, cut_timestamp_str: str, hours: int = 24
    ) -> Tuple[List[str], List[float]]:
        """Devuelve etiquetas y valores reales previos al corte (para graficación en GUI)."""
        cut_ts: pd.Timestamp = pd.to_datetime(cut_timestamp_str)
        idx: Optional[int] = self._index_by_ts.get(cut_ts)
        if idx is None:
            return [], []
        n_points: int = max(1, int(hours * 6))
        start_idx: int = max(0, idx - n_points + 1)
        subset: pd.DataFrame = self.dataframe.iloc[start_idx : idx + 1]
        dates: List[str] = subset["date"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        values: List[float] = [float(v) for v in subset["Appliances"].tolist()]
        return dates, values
