"""Motor desacoplado de recomendaciones de ahorro energético fundamentado en la CFE.

Evalúa hechos observables reportados por el usuario (con soporte explícito para
el valor "Desconocido"), calcula grados de activación gradual y booleana, ordena
las recomendaciones por activación y jerarquía de impacto energético, y genera
avisos específicos sobre datos pendientes por confirmar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


VALID_TRI_STATES: Tuple[str, str, str] = ("Sí", "No", "Desconocido")


def normalize_tri_state(value: Optional[str]) -> str:
    """Normaliza cadenas de entrada a uno de los valores: 'Sí', 'No', 'Desconocido'."""
    if value is None:
        return "Desconocido"
    cleaned: str = str(value).strip().lower()
    if cleaned in {"sí", "si", "s", "yes", "true", "1"}:
        return "Sí"
    if cleaned in {"no", "n", "false", "0"}:
        return "No"
    if cleaned in {"desconocido", "unknown", "?", "", "none", "null", "n/a"}:
        return "Desconocido"
    raise ValueError(
        f"Valor inválido '{value}'. Debe ser 'Sí', 'No' o 'Desconocido'."
    )


@dataclass(frozen=True)
class CFEFacts:
    """Hechos observables de uso de equipos y hábitos eléctricos del hogar."""

    aa_encendido: str = "No"
    aa_temp_c: Optional[float] = None
    luces_encendidas: str = "No"
    habitacion_vacia: str = "No"
    electronicos_standby: str = "No"
    plancha_horario_pico: str = "No"

    def normalized(self) -> CFEFacts:
        """Devuelve una copia con todos los estados ternarios validados y normalizados."""
        temp_val: Optional[float]
        if self.aa_temp_c is None:
            temp_val = None
        else:
            temp_val = float(self.aa_temp_c)
        return CFEFacts(
            aa_encendido=normalize_tri_state(self.aa_encendido),
            aa_temp_c=temp_val,
            luces_encendidas=normalize_tri_state(self.luces_encendidas),
            habitacion_vacia=normalize_tri_state(self.habitacion_vacia),
            electronicos_standby=normalize_tri_state(self.electronicos_standby),
            plancha_horario_pico=normalize_tri_state(self.plancha_horario_pico),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializa los hechos CFE a diccionario."""
        return {
            "aa_encendido": self.aa_encendido,
            "aa_temp_c": self.aa_temp_c,
            "luces_encendidas": self.luces_encendidas,
            "habitacion_vacia": self.habitacion_vacia,
            "electronicos_standby": self.electronicos_standby,
            "plancha_horario_pico": self.plancha_horario_pico,
        }


@dataclass(frozen=True)
class CFERecommendation:
    """Recomendación activa emitida por una regla CFE."""

    regla_id: str
    equipo_habito: str
    tipo_regla: str
    activacion: float
    accion_recomendada: str
    fuente_cfe: str
    detalle_activacion: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializa la recomendación a diccionario JSON-compatible."""
        return {
            "regla_id": self.regla_id,
            "equipo_habito": self.equipo_habito,
            "tipo_regla": self.tipo_regla,
            "activacion": round(self.activacion, 4),
            "accion_recomendada": self.accion_recomendada,
            "fuente_cfe": self.fuente_cfe,
            "detalle_activacion": self.detalle_activacion,
        }


@dataclass(frozen=True)
class CFEConfirmationItem:
    """Elemento pendiente por confirmar debido a entradas con valor 'Desconocido'."""

    regla_id: str
    equipo_habito: str
    campo_pendiente: str
    mensaje: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el elemento pendiente por confirmar."""
        return {
            "regla_id": self.regla_id,
            "equipo_habito": self.equipo_habito,
            "campo_pendiente": self.campo_pendiente,
            "mensaje": self.mensaje,
        }


@dataclass(frozen=True)
class CFEResult:
    """Resultado integral de la evaluación de reglas CFE."""

    hechos_evaluados: CFEFacts
    recomendaciones_activas: List[CFERecommendation] = field(default_factory=list)
    datos_por_confirmar: List[CFEConfirmationItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el resultado del motor CFE."""
        return {
            "hechos_evaluados": self.hechos_evaluados.to_dict(),
            "recomendaciones_activas": [r.to_dict() for r in self.recomendaciones_activas],
            "datos_por_confirmar": [c.to_dict() for c in self.datos_por_confirmar],
        }


class CFERulesEngine:
    """Motor de reglas de ahorro eléctrico CFE (1 regla gradual + 3 reglas booleanas)."""

    # Jerarquía de desempate por impacto energético: CFE-01 > CFE-04 > CFE-03 > CFE-02
    IMPACT_PRIORITY_RANK: Dict[str, int] = {
        "CFE-01": 1,
        "CFE-04": 2,
        "CFE-03": 3,
        "CFE-02": 4,
    }

    def evaluate(self, facts: CFEFacts) -> CFEResult:
        """Evalúa las 4 reglas CFE sobre los hechos proporcionados y ordena las salidas."""
        norm_facts: CFEFacts = facts.normalized()
        activas: List[CFERecommendation] = []
        por_confirmar: List[CFEConfirmationItem] = []

        # --- CFE-01 (Gradual): Aire Acondicionado ---
        self._eval_cfe_01(norm_facts, activas, por_confirmar)

        # --- CFE-02 (Booleana): Iluminación ---
        self._eval_cfe_02(norm_facts, activas, por_confirmar)

        # --- CFE-03 (Booleana): Aparatos electrónicos (stand-by) ---
        self._eval_cfe_03(norm_facts, activas, por_confirmar)

        # --- CFE-04 (Booleana): Planchado / Resistencias térmicas ---
        self._eval_cfe_04(norm_facts, activas, por_confirmar)

        # Orden descendente por grado de activación μ; desempate por jerarquía de impacto energético
        activas.sort(
            key=lambda rec: (
                -round(rec.activacion, 8),
                self.IMPACT_PRIORITY_RANK.get(rec.regla_id, 99),
            )
        )

        return CFEResult(
            hechos_evaluados=norm_facts,
            recomendaciones_activas=activas,
            datos_por_confirmar=por_confirmar,
        )

    @staticmethod
    def _eval_cfe_01(
        facts: CFEFacts,
        activas: List[CFERecommendation],
        por_confirmar: List[CFEConfirmationItem],
    ) -> None:
        """Evalúa CFE-01 (Aire Acondicionado, regla gradual con umbral 24 °C y rampa 6 °C)."""
        if facts.aa_encendido == "Desconocido":
            por_confirmar.append(
                CFEConfirmationItem(
                    regla_id="CFE-01",
                    equipo_habito="Aire Acondicionado (A/A)",
                    campo_pendiente="aa_encendido",
                    mensaje=(
                        "Verificar si el aire acondicionado está encendido y, en caso afirmativo, "
                        "confirmar la temperatura configurada en el termostato (°C)."
                    ),
                )
            )
            return

        if facts.aa_encendido != "Sí":
            return

        if facts.aa_temp_c is None:
            por_confirmar.append(
                CFEConfirmationItem(
                    regla_id="CFE-01",
                    equipo_habito="Aire Acondicionado (A/A)",
                    campo_pendiente="aa_temp_c",
                    mensaje=(
                        "El aire acondicionado está encendido pero se desconoce la temperatura "
                        "del termostato (°C). Confirmar temperatura para evaluar CFE-01."
                    ),
                )
            )
            return

        if facts.aa_temp_c < 24.0:
            mu: float = min(1.0, max(0.0, (24.0 - facts.aa_temp_c) / 6.0))
            activas.append(
                CFERecommendation(
                    regla_id="CFE-01",
                    equipo_habito="Aire Acondicionado (A/A)",
                    tipo_regla="Gradual",
                    activacion=round(mu, 4),
                    accion_recomendada=(
                        "Ajustar el termostato del aire acondicionado a 24–25 °C "
                        "y mantener puertas/ventanas cerradas."
                    ),
                    fuente_cfe=(
                        "Somos más que ahorro (Sección Aire Acondicionado). "
                        "Umbral 24 °C de CFE; rampa 6 °C definida por el equipo."
                    ),
                    detalle_activacion=(
                        f"A/A encendido a {facts.aa_temp_c:.1f} °C (< 24.0 °C) "
                        f"→ μ = min(1, (24.0 - {facts.aa_temp_c:.1f}) / 6.0) = {mu:.4f}"
                    ),
                )
            )

    @staticmethod
    def _eval_cfe_02(
        facts: CFEFacts,
        activas: List[CFERecommendation],
        por_confirmar: List[CFEConfirmationItem],
    ) -> None:
        """Evalúa CFE-02 (Iluminación en habitación vacía, regla booleana)."""
        unknown_fields: List[str] = []
        if facts.luces_encendidas == "Desconocido":
            unknown_fields.append("luces_encendidas")
        if facts.habitacion_vacia == "Desconocido":
            unknown_fields.append("habitacion_vacia")

        if unknown_fields:
            campos_txt: str = " y ".join(
                "si hay luces encendidas" if f == "luces_encendidas" else "si la habitación está vacía"
                for f in unknown_fields
            )
            por_confirmar.append(
                CFEConfirmationItem(
                    regla_id="CFE-02",
                    equipo_habito="Iluminación",
                    campo_pendiente=", ".join(unknown_fields),
                    mensaje=f"Confirmar {campos_txt} para evaluar la regla de iluminación (CFE-02).",
                )
            )
            return

        if facts.luces_encendidas == "Sí" and facts.habitacion_vacia == "Sí":
            activas.append(
                CFERecommendation(
                    regla_id="CFE-02",
                    equipo_habito="Iluminación",
                    tipo_regla="Booleana",
                    activacion=1.0,
                    accion_recomendada=(
                        "Apagar luminarias en habitaciones desocupadas y aprovechar la luz natural."
                    ),
                    fuente_cfe=(
                        "Somos más que ahorro (Sección Iluminación). Condición cualitativa de CFE."
                    ),
                    detalle_activacion="luces_encendidas == 'Sí' y habitacion_vacia == 'Sí' → μ = 1.0",
                )
            )

    @staticmethod
    def _eval_cfe_03(
        facts: CFEFacts,
        activas: List[CFERecommendation],
        por_confirmar: List[CFEConfirmationItem],
    ) -> None:
        """Evalúa CFE-03 (Aparatos electrónicos en stand-by, regla booleana)."""
        if facts.electronicos_standby == "Desconocido":
            por_confirmar.append(
                CFEConfirmationItem(
                    regla_id="CFE-03",
                    equipo_habito="Aparatos electrónicos (stand-by)",
                    campo_pendiente="electronicos_standby",
                    mensaje=(
                        "Confirmar si hay televisores, consolas o cargadores conectados "
                        "en modo espera (stand-by) para evaluar CFE-03."
                    ),
                )
            )
            return

        if facts.electronicos_standby == "Sí":
            activas.append(
                CFERecommendation(
                    regla_id="CFE-03",
                    equipo_habito="Aparatos electrónicos (stand-by)",
                    tipo_regla="Booleana",
                    activacion=1.0,
                    accion_recomendada=(
                        "Desconectar televisores, consolas y cargadores sin uso activo "
                        "o utilizar multicontactos con interruptor."
                    ),
                    fuente_cfe=(
                        "Somos más que ahorro (Aparatos electrónicos) y "
                        "¡Y se hizo la luz! (p. 110). Condición de CFE."
                    ),
                    detalle_activacion="electronicos_standby == 'Sí' → μ = 1.0",
                )
            )

    @staticmethod
    def _eval_cfe_04(
        facts: CFEFacts,
        activas: List[CFERecommendation],
        por_confirmar: List[CFEConfirmationItem],
    ) -> None:
        """Evalúa CFE-04 (Planchado / Resistencias térmicas en horario pico, regla booleana)."""
        if facts.plancha_horario_pico == "Desconocido":
            por_confirmar.append(
                CFEConfirmationItem(
                    regla_id="CFE-04",
                    equipo_habito="Planchado / Resistencias térmicas",
                    campo_pendiente="plancha_horario_pico",
                    mensaje=(
                        "Confirmar si se está planchando o usando resistencias térmicas "
                        "en horario pico vespertino para evaluar CFE-04."
                    ),
                )
            )
            return

        if facts.plancha_horario_pico == "Sí":
            activas.append(
                CFERecommendation(
                    regla_id="CFE-04",
                    equipo_habito="Planchado / Resistencias térmicas",
                    tipo_regla="Booleana",
                    activacion=1.0,
                    accion_recomendada=(
                        "Evitar planchar en horario pico vespertino; acumular prendas para "
                        "una sola sesión y desconectar antes de terminar."
                    ),
                    fuente_cfe="¡Y se hizo la luz! (p. 111). Condición cualitativa de CFE.",
                    detalle_activacion="plancha_horario_pico == 'Sí' → μ = 1.0",
                )
            )
