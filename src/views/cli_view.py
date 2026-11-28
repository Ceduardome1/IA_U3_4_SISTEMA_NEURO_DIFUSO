"""Vista de consola (CLI) para reportar el progreso y resultados del pipeline batch."""

from __future__ import annotations

from typing import Any, Dict, List

from src.models.data_manager import DataValidationReport


class CLIView:
    """Formatea e imprime la bitácora de ejecución del CLI en salida estándar."""

    LINE_WIDTH: int = 88

    def show_banner(self) -> None:
        """Muestra el encabezado de inicio de la fase CLI."""
        print("=" * self.LINE_WIDTH)
        print("  DIAGNÓSTICO DE CONSUMO ELÉCTRICO RESIDENCIAL — FASE CLI (CHRONOS + SUGENO)")
        print("=" * self.LINE_WIDTH)

    def show_step(self, step_num: int, total_steps: int, message: str) -> None:
        """Imprime el progreso de una etapa numerada."""
        print(f"\n[{step_num}/{total_steps}] {message}")

    def show_info(self, message: str) -> None:
        """Imprime un mensaje informativo con sangría."""
        print(f"    -> {message}")

    def show_warning(self, message: str) -> None:
        """Imprime una advertencia visible."""
        print(f"    [ADVERTENCIA] {message}")

    def show_error(self, message: str) -> None:
        """Imprime un error descriptivo."""
        print(f"\n[ERROR] {message}")

    def show_validation_report(self, report: DataValidationReport) -> None:
        """Imprime el resumen de calidad y continuidad del dataset."""
        print("-" * self.LINE_WIDTH)
        print("  RESUMEN DE VALIDACIÓN DE DATOS")
        print("-" * self.LINE_WIDTH)
        print(f"  Fuente               : {report.fuente_datos}")
        print(f"  Registros crudos     : {report.total_registros_crudos:,}")
        print(f"  Nulos en 'date'      : {report.nulos_date}")
        print(f"  Nulos en 'Appliances': {report.nulos_appliances}")
        print(f"  Duplicados en 'date' : {report.duplicados_date}")
        print(f"  Registros válidos    : {report.registros_validos:,}")
        print(f"  Rango temporal       : {report.fecha_inicio}  -->  {report.fecha_fin}")
        print(f"  Brechas != 600 s     : {report.brechas_continuidad}")
        if report.detalle_brechas:
            print("  Primeras brechas detectadas:")
            for gap in report.detalle_brechas[:5]:
                print(
                    f"    * {gap['desde']} -> {gap['hasta']} "
                    f"(delta = {gap['delta_seg']:.0f} s)"
                )

    def show_historical_summary(self, historical_records: List[Dict[str, Any]]) -> None:
        """Muestra la tabla comparativa de los casos históricos obligatorios H1–H3."""
        print("\n" + "=" * self.LINE_WIDTH)
        print("  RESULTADOS DE PRUEBAS HISTÓRICAS OBLIGATORIAS (H1–H3)")
        print("=" * self.LINE_WIDTH)
        header: str = (
            f"{'Caso':<14} {'Objetivo':<17} {'P10':>6} {'P50':>6} {'P90':>6} "
            f"{'Ref':>6} {'Real':>6} {'AE_Ch':>6} {'AE_Bs':>6} {'Prio':>7} {'Cat':<6}"
        )
        print(header)
        print("-" * self.LINE_WIDTH)

        for rec in historical_records:
            sug: Dict[str, Any] = rec["sugeno"]
            prio_str: str = f"{sug['prioridad']:.2f}" if sug["prioridad"] is not None else "N/A"
            cat_str: str = str(sug["categoria"]) if sug["categoria"] is not None else "N/A"
            obj_short: str = str(rec["objetivo_timestamp"])[:16]
            print(
                f"{rec['etiqueta']:<14} {obj_short:<17} "
                f"{rec['p10']:>6.1f} {rec['p50']:>6.1f} {rec['p90']:>6.1f} "
                f"{rec['referencia']:>6.1f} {rec['lectura_real_objetivo']:>6.1f} "
                f"{rec['ae_chronos']:>6.1f} {rec['ae_base']:>6.1f} "
                f"{prio_str:>7} {cat_str:<6}"
            )
            if rec.get("desplazado") and rec.get("nota_desplazamiento"):
                print(f"    * Desplazamiento: {rec['nota_desplazamiento']}")

        print("-" * self.LINE_WIDTH)

    def show_custom_cut_result(self, record: Dict[str, Any]) -> None:
        """Muestra el detalle de un corte individual agregado mediante --corte."""
        sug: Dict[str, Any] = record["sugeno"]
        print("\n" + "-" * self.LINE_WIDTH)
        print(f"  CORTE AGREGADO / ACTUALIZADO EN CACHÉ: {record['corte_usado']}")
        print("-" * self.LINE_WIDTH)
        print(f"  Objetivo (t + 10 min) : {record['objetivo_timestamp']}")
        print(
            f"  Pronóstico Chronos    : P10={record['p10']:.2f} | "
            f"P50={record['p50']:.2f} | P90={record['p90']:.2f} Wh"
        )
        print(f"  Consumo habitual (Ref): {record['referencia']:.2f} Wh")
        if record.get("lectura_real_objetivo") is not None:
            print(
                f"  Lectura real objetivo : {record['lectura_real_objetivo']:.2f} Wh "
                f"(AE_Chronos={record['ae_chronos']:.2f}, AE_Base={record['ae_base']:.2f})"
            )
        if sug["calculable"]:
            print(
                f"  Entradas difusas      : Exceso={sug['exceso_pct']:.2f}% | "
                f"Amplitud={sug['amplitud_pct']:.2f}%"
            )
            print(
                f"  Prioridad Sugeno      : {sug['prioridad']:.2f} ({sug['categoria']})"
            )
        else:
            print(f"  Estado Sugeno         : {sug['mensaje_estado']}")

    def show_completion(self, csv_path: str, json_path: str, total_exploratory: int) -> None:
        """Imprime el cierre de la ejecución CLI con rutas de artefactos generados."""
        print("\n" + "=" * self.LINE_WIDTH)
        print("  FASE CLI FINALIZADA EXITOSAMENTE")
        print("=" * self.LINE_WIDTH)
        print(f"  Serie procesada       : {csv_path}")
        print(f"  Caché de pronósticos  : {json_path}")
        print(f"  Cortes en caché GUI   : {total_exploratory}")
        print("  Siguiente paso        : Ejecute 'python app_gui.py' para abrir la interfaz gráfica.")
        print("=" * self.LINE_WIDTH)
