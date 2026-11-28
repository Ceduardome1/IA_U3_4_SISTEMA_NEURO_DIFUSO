"""Wrapper local del modelo preentrenado amazon/chronos-bolt-tiny.

Ejecuta pronósticos probabilísticos a 1 paso (próximos 10 minutos) a partir de
una ventana de contexto de 144 lecturas (24 horas), extrayendo los cuantiles
P10, P50 (pronóstico central) y P90.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import torch


DEFAULT_MODEL_ID: str = "amazon/chronos-bolt-tiny"
QUANTILE_LEVELS: List[float] = [0.1, 0.5, 0.9]


@dataclass(frozen=True)
class ForecastQuantiles:
    """Cuantiles probabilísticos devueltos por Chronos-Bolt Tiny para t + 10 min."""

    p10: float
    p50: float
    p90: float

    def to_dict(self) -> dict[str, float]:
        """Serializa los cuantiles a diccionario."""
        return {
            "p10": round(self.p10, 4),
            "p50": round(self.p50, 4),
            "p90": round(self.p90, 4),
        }


class ForecasterChronos:
    """Encapsula la carga y ejecución de inferencia con amazon/chronos-bolt-tiny."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        self.model_id: str = model_id
        self.device: str = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipeline: Optional[Any] = None

    @property
    def is_loaded(self) -> bool:
        """Indica si el pipeline del modelo ya se encuentra cargado en memoria."""
        return self._pipeline is not None

    def load_model(self) -> None:
        """Descarga (si no está en caché) y carga amazon/chronos-bolt-tiny."""
        if self._pipeline is not None:
            return

        try:
            from chronos import BaseChronosPipeline
        except ImportError as exc:
            raise RuntimeError(
                "No se encontró la librería 'chronos-forecasting'. "
                "Instale las dependencias con: pip install -r requirements.txt"
            ) from exc

        try:
            try:
                self._pipeline = BaseChronosPipeline.from_pretrained(
                    self.model_id,
                    device_map=self.device,
                    dtype=torch.float32,
                )
            except TypeError:
                # Compatibilidad con versiones anteriores que usan torch_dtype
                self._pipeline = BaseChronosPipeline.from_pretrained(
                    self.model_id,
                    device_map=self.device,
                    torch_dtype=torch.float32,
                )
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo cargar ni descargar el modelo '{self.model_id}' desde Hugging Face. "
                "Si trabaja sin conexión, asegúrese de haber descargado el modelo previamente en "
                f"la caché local de Hugging Face. Detalle técnico: {exc}"
            ) from exc

    def predict_single(self, context_values: np.ndarray) -> ForecastQuantiles:
        """Genera el pronóstico (P10, P50, P90) para una única ventana de contexto."""
        results: List[ForecastQuantiles] = self.predict_batch([context_values], batch_size=1)
        return results[0]

    def predict_batch(
        self,
        contexts: List[np.ndarray],
        batch_size: int = 32,
    ) -> List[ForecastQuantiles]:
        """Ejecuta pronósticos probabilísticos por lotes para acelerar la fase CLI."""
        if not contexts:
            return []

        if self._pipeline is None:
            self.load_model()

        assert self._pipeline is not None
        predictions: List[ForecastQuantiles] = []

        for start in range(0, len(contexts), batch_size):
            chunk: List[np.ndarray] = contexts[start : start + batch_size]
            tensor_batch: torch.Tensor = torch.tensor(
                np.stack([np.asarray(c, dtype=np.float32) for c in chunk], axis=0),
                dtype=torch.float32,
            )

            with torch.no_grad():
                quantiles_tensor, _ = self._pipeline.predict_quantiles(
                    tensor_batch,
                    prediction_length=1,
                    quantile_levels=QUANTILE_LEVELS,
                )

            # quantiles_tensor tiene forma (batch_size, prediction_length=1, num_quantiles=3)
            q_np: np.ndarray = quantiles_tensor.detach().cpu().numpy()
            for row_idx in range(q_np.shape[0]):
                p10: float = float(q_np[row_idx, 0, 0])
                p50: float = float(q_np[row_idx, 0, 1])
                p90: float = float(q_np[row_idx, 0, 2])
                # Garantizar orden cuantílico no decreciente ante posibles redondeos numéricos
                p10_ord, p50_ord, p90_ord = self._ensure_quantile_order(p10, p50, p90)
                predictions.append(ForecastQuantiles(p10=p10_ord, p50=p50_ord, p90=p90_ord))

        return predictions

    @staticmethod
    def _ensure_quantile_order(p10: float, p50: float, p90: float) -> Tuple[float, float, float]:
        """Asegura P10 <= P50 <= P90 y evita valores negativos de consumo en Wh."""
        ordered: List[float] = sorted([max(0.0, p10), max(0.0, p50), max(0.0, p90)])
        return ordered[0], ordered[1], ordered[2]
