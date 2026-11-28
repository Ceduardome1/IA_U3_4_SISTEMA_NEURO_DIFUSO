"""Suite de pruebas automatizadas de verificación contra ERS.md (C1–C6 y H1–H3)."""

from __future__ import annotations

from pathlib import Path
import unittest

from src.controllers.gui_controller import GUIController
from src.models.cfe_rules_engine import CFEFacts, CFERulesEngine
from src.models.sugeno_engine import SugenoEngine


class TestSugenoAndCFEEngines(unittest.TestCase):
    """Verifica el comportamiento matemático exacto de SugenoEngine y CFERulesEngine."""

    def setUp(self) -> None:
        self.sugeno: SugenoEngine = SugenoEngine()
        self.cfe: CFERulesEngine = CFERulesEngine()

    def test_c1_consumo_habitual(self) -> None:
        """C1: P10=56, P50=80, P90=104, Ref=80 -> R2 (w=1.0, z=20) -> 20.00 (Baja), sin alertas CFE."""
        res = self.sugeno.evaluate_from_forecast(56.0, 80.0, 104.0, 80.0)
        self.assertTrue(res.calculable)
        self.assertIsNotNone(res.exceso_pct)
        self.assertIsNotNone(res.amplitud_pct)
        assert res.exceso_pct is not None and res.amplitud_pct is not None
        self.assertAlmostEqual(res.exceso_pct, 0.0, places=6)
        self.assertAlmostEqual(res.amplitud_pct, 60.0, places=6)
        self.assertEqual([r.regla_id for r in res.reglas_activadas], ["R2"])
        self.assertAlmostEqual(res.reglas_activadas[0].peso_w, 1.0, places=6)
        self.assertEqual(res.prioridad, 20.00)
        self.assertEqual(res.categoria, "Baja")

        cfe_res = self.cfe.evaluate(CFEFacts())
        self.assertEqual(cfe_res.recomendaciones_activas, [])
        self.assertEqual(cfe_res.datos_por_confirmar, [])

    def test_c2_exceso_moderado(self) -> None:
        """C2: P10=96, P50=120, P90=144, Ref=80 -> R5 (w=0.8, z=55) -> 55.00 (Media), CFE-03 y CFE-01."""
        res = self.sugeno.evaluate_from_forecast(96.0, 120.0, 144.0, 80.0)
        self.assertTrue(res.calculable)
        assert res.exceso_pct is not None and res.amplitud_pct is not None
        self.assertAlmostEqual(res.exceso_pct, 50.0, places=6)
        self.assertAlmostEqual(res.amplitud_pct, 60.0, places=6)
        self.assertEqual([r.regla_id for r in res.reglas_activadas], ["R5"])
        self.assertAlmostEqual(res.reglas_activadas[0].peso_w, 0.8, places=6)
        self.assertEqual(res.prioridad, 55.00)
        self.assertEqual(res.categoria, "Media")

        cfe_res = self.cfe.evaluate(
            CFEFacts(
                aa_encendido="Sí",
                aa_temp_c=21.0,
                electronicos_standby="Sí",
            )
        )
        self.assertEqual([r.regla_id for r in cfe_res.recomendaciones_activas], ["CFE-03", "CFE-01"])
        self.assertAlmostEqual(cfe_res.recomendaciones_activas[0].activacion, 1.0, places=4)
        self.assertAlmostEqual(cfe_res.recomendaciones_activas[1].activacion, 0.5, places=4)
        self.assertEqual(cfe_res.datos_por_confirmar, [])

    def test_c3_exceso_y_banda_amplia(self) -> None:
        """C3: P10=96, P50=144, P90=176, Ref=80 -> R9 (w=1.0, z=100) -> 100.00 (Alta), CFE-02."""
        res = self.sugeno.evaluate_from_forecast(96.0, 144.0, 176.0, 80.0)
        self.assertTrue(res.calculable)
        assert res.exceso_pct is not None and res.amplitud_pct is not None
        self.assertAlmostEqual(res.exceso_pct, 80.0, places=6)
        self.assertAlmostEqual(res.amplitud_pct, 100.0, places=6)
        self.assertEqual([r.regla_id for r in res.reglas_activadas], ["R9"])
        self.assertAlmostEqual(res.reglas_activadas[0].peso_w, 1.0, places=6)
        self.assertEqual(res.prioridad, 100.00)
        self.assertEqual(res.categoria, "Alta")

        cfe_res = self.cfe.evaluate(
            CFEFacts(
                luces_encendidas="Sí",
                habitacion_vacia="Sí",
            )
        )
        self.assertEqual([r.regla_id for r in cfe_res.recomendaciones_activas], ["CFE-02"])
        self.assertAlmostEqual(cfe_res.recomendaciones_activas[0].activacion, 1.0, places=4)

    def test_c4_dato_desconocido(self) -> None:
        """C4: Igual que C2 pero aa_temp_c=None -> Prioridad 55.00; CFE-01 no dispara y pide confirmación."""
        res = self.sugeno.evaluate_from_forecast(96.0, 120.0, 144.0, 80.0)
        self.assertEqual(res.prioridad, 55.00)
        self.assertEqual(res.categoria, "Media")

        cfe_res = self.cfe.evaluate(
            CFEFacts(
                aa_encendido="Sí",
                aa_temp_c=None,
                electronicos_standby="Sí",
            )
        )
        self.assertEqual([r.regla_id for r in cfe_res.recomendaciones_activas], ["CFE-03"])
        self.assertEqual([c.regla_id for c in cfe_res.datos_por_confirmar], ["CFE-01"])
        self.assertEqual(cfe_res.datos_por_confirmar[0].campo_pendiente, "aa_temp_c")

    def test_c5_sin_referencia(self) -> None:
        """C5: Referencia None o 0 -> muestra cuantiles 96/120/144 y prioridad queda sin calcular."""
        for bad_ref in (None, 0.0):
            res = self.sugeno.evaluate_from_forecast(96.0, 120.0, 144.0, bad_ref)
            self.assertFalse(res.calculable)
            self.assertIsNone(res.prioridad)
            self.assertIsNone(res.categoria)
            self.assertEqual(res.p10, 96.0)
            self.assertEqual(res.p50, 120.0)
            self.assertEqual(res.p90, 144.0)

    def test_c6_traslape_manual(self) -> None:
        """C6: P10=72, P50=100, P90=104, Ref=80 -> 4 reglas (R1:0.4, R2:0.2, R4:0.2, R5:0.2) -> 28.00."""
        res = self.sugeno.evaluate_from_forecast(72.0, 100.0, 104.0, 80.0)
        self.assertTrue(res.calculable)
        assert res.exceso_pct is not None and res.amplitud_pct is not None
        self.assertAlmostEqual(res.exceso_pct, 25.0, places=6)
        self.assertAlmostEqual(res.amplitud_pct, 40.0, places=6)

        weights = {r.regla_id: round(r.peso_w, 6) for r in res.reglas_activadas}
        self.assertEqual(weights, {"R1": 0.4, "R2": 0.2, "R4": 0.2, "R5": 0.2})
        self.assertAlmostEqual(res.numerador or 0.0, 28.0, places=6)
        self.assertAlmostEqual(res.denominador or 0.0, 1.0, places=6)
        self.assertEqual(res.prioridad, 28.00)
        self.assertEqual(res.categoria, "Baja")

    def test_saturacion_mayor_a_100_por_ciento(self) -> None:
        """Verifica saturación μ = 1.0 en 'alto' y 'amplia' para entradas > 100%."""
        res = self.sugeno.evaluate_fuzzy_inputs(exceso_pct=160.0, amplitud_pct=210.0)
        self.assertTrue(res.calculable)
        self.assertAlmostEqual(res.pertenencias_exceso["alto"], 1.0, places=6)
        self.assertAlmostEqual(res.pertenencias_amplitud["amplia"], 1.0, places=6)
        self.assertEqual(res.prioridad, 100.00)
        self.assertEqual(res.categoria, "Alta")

    def test_jerarquia_desempate_cfe(self) -> None:
        """Verifica el orden de desempate CFE-01 > CFE-04 > CFE-03 > CFE-02 cuando todas tienen μ=1.0."""
        cfe_res = self.cfe.evaluate(
            CFEFacts(
                aa_encendido="Sí",
                aa_temp_c=18.0,  # μ = 1.0
                luces_encendidas="Sí",
                habitacion_vacia="Sí",  # μ = 1.0
                electronicos_standby="Sí",  # μ = 1.0
                plancha_horario_pico="Sí",  # μ = 1.0
            )
        )
        self.assertEqual(
            [r.regla_id for r in cfe_res.recomendaciones_activas],
            ["CFE-01", "CFE-04", "CFE-03", "CFE-02"],
        )


class TestArtifactsAndGUIController(unittest.TestCase):
    """Verifica la carga desacoplada de artifacts/ y todos los casos en GUIController."""

    def test_artifacts_and_controlled_cases(self) -> None:
        project_root: Path = Path(__file__).resolve().parent.parent
        controller: GUIController = GUIController(project_root=project_root)

        ok, msg = controller.validate_artifacts()
        self.assertTrue(ok, msg)
        controller.load_artifacts()

        # Verificar casos históricos H1–H3
        historical = controller.get_historical_cases()
        self.assertEqual(len(historical), 3)
        self.assertEqual([h["caso_id"] for h in historical], ["H1", "H2", "H3"])
        for h in historical:
            self.assertIsNotNone(h["p10"])
            self.assertIsNotNone(h["p50"])
            self.assertIsNotNone(h["p90"])
            self.assertIsNotNone(h["referencia"])
            self.assertTrue(h["sugeno"]["calculable"])

        # Verificar todos los casos controlados C1–C6 desde GUIController
        evaluations = controller.run_all_controlled_cases()
        self.assertEqual(len(evaluations), 6)
        for ev in evaluations:
            self.assertTrue(ev.cumple_esperado, f"{ev.spec.case_id}: {ev.detalle_verificacion}")


if __name__ == "__main__":
    unittest.main()
