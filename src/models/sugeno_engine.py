"""Motor de inferencia difusa Sugeno de orden cero implementado en Python/NumPy puro.

Evalúa la prioridad de revisión del consumo eléctrico residencial a partir del
porcentaje de exceso sobre el consumo habitual y la amplitud relativa de la banda
predictiva [P10, P90] emitida por Chronos-Bolt Tiny.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SugenoRuleDefinition:
    """Definición inmutable de una regla Sugeno de orden cero."""

    regla_id: str
    termino_exceso: str
    termino_amplitud: str
    constante_z: float
    justificacion: str


@dataclass(frozen=True)
class ActivatedRule:
    """Traza de evaluación individual de una regla difusa."""

    regla_id: str
    termino_exceso: str
    termino_amplitud: str
    mu_exceso: float
    mu_amplitud: float
    peso_w: float
    constante_z: float
    producto_wz: float
    justificacion: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializa la regla evaluada a diccionario JSON-compatible."""
        return {
            "regla_id": self.regla_id,
            "termino_exceso": self.termino_exceso,
            "termino_amplitud": self.termino_amplitud,
            "mu_exceso": round(self.mu_exceso, 6),
            "mu_amplitud": round(self.mu_amplitud, 6),
            "peso_w": round(self.peso_w, 6),
            "constante_z": self.constante_z,
            "producto_wz": round(self.producto_wz, 6),
            "justificacion": self.justificacion,
        }


@dataclass(frozen=True)
class SugenoResult:
    """Resultado trazable de la inferencia difusa Sugeno de orden cero."""

    calculable: bool
    p10: float
    p50: float
    p90: float
    referencia: Optional[float]
    exceso_pct: Optional[float]
    amplitud_pct: Optional[float]
    pertenencias_exceso: Dict[str, float] = field(default_factory=dict)
    pertenencias_amplitud: Dict[str, float] = field(default_factory=dict)
    reglas_activadas: List[ActivatedRule] = field(default_factory=list)
    todas_las_reglas: List[ActivatedRule] = field(default_factory=list)
    numerador: Optional[float] = None
    denominador: Optional[float] = None
    prioridad: Optional[float] = None
    categoria: Optional[str] = None
    mensaje_estado: str = "OK"

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el resultado completo a un diccionario JSON-compatible."""
        return {
            "calculable": self.calculable,
            "p10": round(self.p10, 4),
            "p50": round(self.p50, 4),
            "p90": round(self.p90, 4),
            "referencia": round(self.referencia, 4) if self.referencia is not None else None,
            "exceso_pct": round(self.exceso_pct, 4) if self.exceso_pct is not None else None,
            "amplitud_pct": round(self.amplitud_pct, 4) if self.amplitud_pct is not None else None,
            "pertenencias_exceso": {k: round(v, 6) for k, v in self.pertenencias_exceso.items()},
            "pertenencias_amplitud": {k: round(v, 6) for k, v in self.pertenencias_amplitud.items()},
            "reglas_activadas": [r.to_dict() for r in self.reglas_activadas],
            "numerador": round(self.numerador, 6) if self.numerador is not None else None,
            "denominador": round(self.denominador, 6) if self.denominador is not None else None,
            "prioridad": self.prioridad,
            "categoria": self.categoria,
            "mensaje_estado": self.mensaje_estado,
        }


class SugenoEngine:
    """Motor difuso Sugeno de orden cero (3x3 = 9 reglas) con trazabilidad completa."""

    EXCESO_TERMS: Tuple[str, str, str] = ("bajo", "medio", "alto")
    AMPLITUD_TERMS: Tuple[str, str, str] = ("estrecha", "media", "amplia")

    EXCESO_PARAMS: Dict[str, Tuple[str, Tuple[float, ...]]] = {
        "bajo": ("trap", (0.0, 0.0, 15.0, 35.0)),
        "medio": ("tri", (20.0, 45.0, 70.0)),
        "alto": ("trap", (55.0, 75.0, 100.0, math.inf)),
    }

    AMPLITUD_PARAMS: Dict[str, Tuple[str, Tuple[float, ...]]] = {
        "estrecha": ("trap", (0.0, 0.0, 25.0, 50.0)),
        "media": ("tri", (35.0, 60.0, 85.0)),
        "amplia": ("trap", (70.0, 90.0, 100.0, math.inf)),
    }

    RULES: Tuple[SugenoRuleDefinition, ...] = (
        SugenoRuleDefinition(
            regla_id="R1",
            termino_exceso="bajo",
            termino_amplitud="estrecha",
            constante_z=10.0,
            justificacion="Consumo dentro de lo habitual y alta certeza.",
        ),
        SugenoRuleDefinition(
            regla_id="R2",
            termino_exceso="bajo",
            termino_amplitud="media",
            constante_z=20.0,
            justificacion="Sin exceso relevante, ligera variabilidad esperada.",
        ),
        SugenoRuleDefinition(
            regla_id="R3",
            termino_exceso="bajo",
            termino_amplitud="amplia",
            constante_z=35.0,
            justificacion="Sin exceso central, pero alta incertidumbre sugiere vigilancia preventiva.",
        ),
        SugenoRuleDefinition(
            regla_id="R4",
            termino_exceso="medio",
            termino_amplitud="estrecha",
            constante_z=45.0,
            justificacion="Incremento moderado confirmado con banda estrecha.",
        ),
        SugenoRuleDefinition(
            regla_id="R5",
            termino_exceso="medio",
            termino_amplitud="media",
            constante_z=55.0,
            justificacion="Incremento moderado con incertidumbre intermedia.",
        ),
        SugenoRuleDefinition(
            regla_id="R6",
            termino_exceso="medio",
            termino_amplitud="amplia",
            constante_z=70.0,
            justificacion="Incremento moderado con riesgo de pico alto por banda amplia.",
        ),
        SugenoRuleDefinition(
            regla_id="R7",
            termino_exceso="alto",
            termino_amplitud="estrecha",
            constante_z=80.0,
            justificacion="Exceso severo confirmado con alta certeza.",
        ),
        SugenoRuleDefinition(
            regla_id="R8",
            termino_exceso="alto",
            termino_amplitud="media",
            constante_z=90.0,
            justificacion="Exceso severo con variabilidad considerable.",
        ),
        SugenoRuleDefinition(
            regla_id="R9",
            termino_exceso="alto",
            termino_amplitud="amplia",
            constante_z=100.0,
            justificacion="Máxima prioridad: exceso crítico e incertidumbre extrema.",
        ),
    )

    @staticmethod
    def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
        """Evalúa una función de pertenencia trapezoidal (soporta d = inf y hombros a == b)."""
        x_arr: np.ndarray = np.asarray(x, dtype=np.float64)

        if b > a:
            left: np.ndarray = (x_arr - a) / (b - a)
        else:
            left = np.where(x_arr >= a, 1.0, 0.0)

        if math.isinf(d):
            right: np.ndarray = np.ones_like(x_arr, dtype=np.float64)
        elif d > c:
            right = (d - x_arr) / (d - c)
        else:
            right = np.where(x_arr <= d, 1.0, 0.0)

        return np.clip(np.minimum(left, right), 0.0, 1.0)

    @staticmethod
    def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """Evalúa una función de pertenencia triangular."""
        x_arr: np.ndarray = np.asarray(x, dtype=np.float64)

        if b > a:
            left: np.ndarray = (x_arr - a) / (b - a)
        else:
            left = np.where(x_arr >= a, 1.0, 0.0)

        if c > b:
            right: np.ndarray = (c - x_arr) / (c - b)
        else:
            right = np.where(x_arr <= c, 1.0, 0.0)

        return np.clip(np.minimum(left, right), 0.0, 1.0)

    @classmethod
    def _eval_mf_array(
        cls, x: np.ndarray, mf_type: str, params: Tuple[float, ...]
    ) -> np.ndarray:
        """Despacha la evaluación de una función de pertenencia sobre un arreglo NumPy."""
        if mf_type == "trap":
            a, b, c, d = params
            return cls.trapmf(x, a, b, c, d)
        if mf_type == "tri":
            a, b, c = params
            return cls.trimf(x, a, b, c)
        raise ValueError(f"Tipo de función de pertenencia no soportado: {mf_type}")

    @classmethod
    def evaluate_exceso_curves(cls, grid: np.ndarray) -> Dict[str, np.ndarray]:
        """Genera las curvas de pertenencia de Exceso (%) sobre una malla para graficación."""
        return {
            term: cls._eval_mf_array(grid, mf_type, params)
            for term, (mf_type, params) in cls.EXCESO_PARAMS.items()
        }

    @classmethod
    def evaluate_amplitud_curves(cls, grid: np.ndarray) -> Dict[str, np.ndarray]:
        """Genera las curvas de pertenencia de Amplitud relativa (%) sobre una malla."""
        return {
            term: cls._eval_mf_array(grid, mf_type, params)
            for term, (mf_type, params) in cls.AMPLITUD_PARAMS.items()
        }

    @classmethod
    def fuzzify_exceso(cls, exceso_pct: float) -> Dict[str, float]:
        """Calcula los grados de pertenencia para Exceso de consumo (%)."""
        val_arr: np.ndarray = np.array([max(0.0, float(exceso_pct))], dtype=np.float64)
        return {
            term: float(cls._eval_mf_array(val_arr, mf_type, params)[0])
            for term, (mf_type, params) in cls.EXCESO_PARAMS.items()
        }

    @classmethod
    def fuzzify_amplitud(cls, amplitud_pct: float) -> Dict[str, float]:
        """Calcula los grados de pertenencia para Amplitud relativa de la banda (%)."""
        val_arr: np.ndarray = np.array([max(0.0, float(amplitud_pct))], dtype=np.float64)
        return {
            term: float(cls._eval_mf_array(val_arr, mf_type, params)[0])
            for term, (mf_type, params) in cls.AMPLITUD_PARAMS.items()
        }

    @staticmethod
    def categorize_priority(prioridad: float) -> str:
        """Clasifica la prioridad en Baja [0, 39.99], Media [40.00, 69.99] o Alta [70.00, 100.00]."""
        if prioridad < 40.0:
            return "Baja"
        if prioridad < 70.0:
            return "Media"
        return "Alta"

    def evaluate_from_forecast(
        self,
        p10: float,
        p50: float,
        p90: float,
        referencia: Optional[float],
    ) -> SugenoResult:
        """Calcula las entradas difusas a partir de (P10, P50, P90, referencia) y evalúa Sugeno."""
        p10_f: float = float(p10)
        p50_f: float = float(p50)
        p90_f: float = float(p90)

        if referencia is None or math.isnan(float(referencia)) or float(referencia) <= 0.0:
            return SugenoResult(
                calculable=False,
                p10=p10_f,
                p50=p50_f,
                p90=p90_f,
                referencia=None if referencia is None else float(referencia),
                exceso_pct=None,
                amplitud_pct=None,
                pertenencias_exceso={},
                pertenencias_amplitud={},
                reglas_activadas=[],
                todas_las_reglas=[],
                numerador=None,
                denominador=None,
                prioridad=None,
                categoria=None,
                mensaje_estado=(
                    "Referencia faltante o igual a cero: se muestran los cuantiles pronosticados "
                    "(P10, P50, P90), pero la prioridad difusa queda sin calcular."
                ),
            )

        ref_f: float = float(referencia)
        exceso_pct: float = max(0.0, ((p50_f - ref_f) / ref_f) * 100.0)
        amplitud_pct: float = max(0.0, ((p90_f - p10_f) / ref_f) * 100.0)

        return self.evaluate_fuzzy_inputs(
            exceso_pct=exceso_pct,
            amplitud_pct=amplitud_pct,
            p10=p10_f,
            p50=p50_f,
            p90=p90_f,
            referencia=ref_f,
        )

    def evaluate_fuzzy_inputs(
        self,
        exceso_pct: float,
        amplitud_pct: float,
        p10: float = 0.0,
        p50: float = 0.0,
        p90: float = 0.0,
        referencia: Optional[float] = None,
    ) -> SugenoResult:
        """Evalúa directamente el motor Sugeno de orden cero dados Exceso (%) y Amplitud (%)."""
        ex_val: float = max(0.0, float(exceso_pct))
        amp_val: float = max(0.0, float(amplitud_pct))

        mu_exceso: Dict[str, float] = self.fuzzify_exceso(ex_val)
        mu_amplitud: Dict[str, float] = self.fuzzify_amplitud(amp_val)

        todas_reglas: List[ActivatedRule] = []
        reglas_activadas: List[ActivatedRule] = []
        numerador: float = 0.0
        denominador: float = 0.0

        for rule in self.RULES:
            m_ex: float = mu_exceso[rule.termino_exceso]
            m_amp: float = mu_amplitud[rule.termino_amplitud]
            peso_w: float = min(m_ex, m_amp)
            prod_wz: float = peso_w * rule.constante_z

            evaluated = ActivatedRule(
                regla_id=rule.regla_id,
                termino_exceso=rule.termino_exceso,
                termino_amplitud=rule.termino_amplitud,
                mu_exceso=m_ex,
                mu_amplitud=m_amp,
                peso_w=peso_w,
                constante_z=rule.constante_z,
                producto_wz=prod_wz,
                justificacion=rule.justificacion,
            )
            todas_reglas.append(evaluated)

            if peso_w > 0.0:
                reglas_activadas.append(evaluated)
                numerador += prod_wz
                denominador += peso_w

        if denominador <= 0.0:
            return SugenoResult(
                calculable=False,
                p10=float(p10),
                p50=float(p50),
                p90=float(p90),
                referencia=referencia,
                exceso_pct=ex_val,
                amplitud_pct=amp_val,
                pertenencias_exceso=mu_exceso,
                pertenencias_amplitud=mu_amplitud,
                reglas_activadas=[],
                todas_las_reglas=todas_reglas,
                numerador=0.0,
                denominador=0.0,
                prioridad=None,
                categoria=None,
                mensaje_estado="Ninguna regla difusa se activó para los valores proporcionados.",
            )

        prioridad_raw: float = numerador / denominador
        prioridad_rounded: float = round(prioridad_raw, 2)
        categoria: str = self.categorize_priority(prioridad_rounded)

        return SugenoResult(
            calculable=True,
            p10=float(p10),
            p50=float(p50),
            p90=float(p90),
            referencia=referencia,
            exceso_pct=ex_val,
            amplitud_pct=amp_val,
            pertenencias_exceso=mu_exceso,
            pertenencias_amplitud=mu_amplitud,
            reglas_activadas=reglas_activadas,
            todas_las_reglas=todas_reglas,
            numerador=numerador,
            denominador=denominador,
            prioridad=prioridad_rounded,
            categoria=categoria,
            mensaje_estado="Cálculo difuso completado correctamente.",
        )
