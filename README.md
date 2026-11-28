# Diagnóstico del Consumo Eléctrico Residencial con Lógica Difusa y Pronóstico Probabilístico

**Institución:** Tecnológico Nacional de México — Campus Culiacán (Inteligencia Artificial)  
**Arquitectura:** Modelo-Vista-Controlador (MVC) estricta en Python 3.10+ (POO + tipado estricto)

---

## Descripción General

Aplicación local en Python desacoplada en dos fases mediante persistencia en `artifacts/`:

1. **Fase CLI (`cli_pipeline.py`) — Adquisición, Validación e Inferencia Batch:**
   - Descarga automáticamente la partición `train` del dataset *Smart Home Appliance Energy Prediction* (`hoangbang/smart-home-energy-prediction`) desde Hugging Face y el modelo preentrenado `amazon/chronos-bolt-tiny`.
   - Valida valores nulos, duplicados y continuidad estricta cada 10 minutos (`600 s`).
   - Extrae ventanas de contexto de **144 lecturas consecutivas (24 h)** y calcula el **consumo habitual (referencia)** como la mediana de los **14 días naturales previos** a la misma hora y minuto exactos de $t + 10\text{ min}$.
   - Ejecuta pronósticos probabilísticos ($P_{10}, P_{50}, P_{90}$) sobre los casos históricos obligatorios (`H1`–`H3`) y una muestra distribuida de cortes exploratorios válidos, persistiendo `artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`.

2. **Fase GUI (`app_gui.py`) — Consulta, Simulación y Visualización Offline:**
   - Interfaz gráfica modular en `Tkinter` + `Matplotlib` que consume exclusivamente los artefactos persistidos en `artifacts/`.
   - **Motor Difuso Sugeno de Orden Cero (`src/models/sugeno_engine.py`)** en Python/NumPy puro (sin `scikit-fuzzy`), con matriz de 9 reglas (3×3), operador AND = `min`, desfusificación por promedio ponderado y trazabilidad completa.
   - **Motor Desacoplado de Recomendaciones CFE (`src/models/cfe_rules_engine.py`)** con 1 regla gradual (`CFE-01`, aire acondicionado) y 3 reglas booleanas (`CFE-02`, `CFE-03`, `CFE-04`), soporte explícito para `"Desconocido"` y ordenamiento por activación $\mu$ + jerarquía de impacto (`CFE-01 > CFE-04 > CFE-03 > CFE-02`).

---

## Estructura del Proyecto

```text
.
├── data/
│   └── raw/                              # Descarga cruda del dataset Hugging Face
├── artifacts/
│   ├── historico_procesado.csv           # Serie temporal limpia, ordenada y con referencias de 14 días
│   └── resultados_cache.json             # Pronósticos Chronos (H1-H3 + cortes exploratorios) y métricas
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── data_manager.py               # Carga, limpieza, validación de continuidad y mediana 14 días
│   │   ├── forecaster_chronos.py         # Wrapper local de amazon/chronos-bolt-tiny (P10, P50, P90)
│   │   ├── sugeno_engine.py              # Motor difuso Sugeno de orden cero (3x3 reglas) y traza
│   │   └── cfe_rules_engine.py           # Motor de reglas CFE (gradual + booleanas, desconocidos, orden)
│   ├── controllers/
│   │   ├── __init__.py
│   │   ├── cli_controller.py             # Orquestación de descarga, batch de pronósticos y persistencia
│   │   └── gui_controller.py             # Validación de consultas GUI, invocación de motores y control de vistas
│   └── views/
│       ├── __init__.py
│       ├── cli_view.py                   # Salida formateada y bitácora de ejecución en consola
│       ├── main_window.py                # Ventana principal de navegación modular
│       ├── explorer_window.py            # Ventana 1: Explorador temporal, hechos CFE y gráfica Sugeno
│       ├── historical_window.py          # Ventana 2: Resultados H1-H3 y comparativa vs persistencia
│       └── controlled_window.py          # Ventana 3: Pruebas C1-C5 + Caso de traslape (C6) manual
├── tests/
│   └── test_verification.py              # Pruebas automatizadas de Sugeno, CFE, C1-C6 y H1-H3
├── cli_pipeline.py                       # Entrypoint CLI
├── app_gui.py                            # Entrypoint GUI
├── requirements.txt
└── README.md
```

---

## Ubicación del Modelo Preentrenado y Datos

* **Modelo preentrenado (`amazon/chronos-bolt-tiny`, ~34.6 MB):**  
  Se descarga y almacena automáticamente mediante `huggingface_hub` en la caché local de Hugging Face del usuario:
  * **Linux / macOS:** `~/.cache/huggingface/hub/models--amazon--chronos-bolt-tiny/`
  * **Windows:** `%USERPROFILE%\.cache\huggingface\hub\models--amazon--chronos-bolt-tiny\`
  * Dentro de `snapshots/<hash>/` se ubican `config.json` y `model.safetensors` (enlazados a `blobs/`). En ejecuciones posteriores de `cli_pipeline.py`, el modelo se carga directamente desde esta caché sin volver a descargarlo.  
  * Si deseas cambiar la ruta de almacenamiento de la caché, define la variable de entorno `HF_HOME` o `HF_HUB_CACHE` antes de ejecutar `cli_pipeline.py`.
* **Dataset crudo (`hoangbang/smart-home-energy-prediction`, split `train`):**  
  Se guarda dentro del repositorio en `data/raw/smart_home_train_raw.parquet`.
* **Artefactos procesados para la GUI (operación 100% offline):**  
  Se persisten en `artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`. La interfaz gráfica (`app_gui.py`) consume únicamente estos archivos y no requiere cargar el modelo Chronos ni conexión a Internet.

---

## Instalación

1. Asegúrate de contar con **Python 3.10+** con soporte para `tkinter`.
2. Crea o activa tu entorno virtual e instala las dependencias:

```bash
pip install -r requirements.txt
```

---

## Ejecución

### 1. Fase CLI (Obligatoria la primera vez)

Descarga el dataset y `amazon/chronos-bolt-tiny`, ejecuta los pronósticos para `H1`–`H3` y los cortes exploratorios, y genera los archivos en `artifacts/`:

```bash
python cli_pipeline.py
```

Opciones adicionales del CLI:

```bash
# Agregar o actualizar un corte específico en el caché sin regenerar todo:
python cli_pipeline.py --corte "2016-03-01 18:50"

# Forzar redescarga y regeneración completa de todos los artefactos:
python cli_pipeline.py --force

# Cambiar el espaciado en horas de los cortes exploratorios (por defecto 6 h):
python cli_pipeline.py --step-hours 6
```

### 2. Fase GUI (Offline sobre `artifacts/`)

Una vez generados los artefactos, inicia la interfaz gráfica modular:

```bash
python app_gui.py
```

> Si intentas iniciar `app_gui.py` sin haber ejecutado previamente `cli_pipeline.py`, el sistema mostrará una alerta clara indicando el comando requerido.

---

## Pruebas Automatizadas de Verificación

Ejecuta la suite de verificación sobre `SugenoEngine`, `CFERulesEngine`, los casos controlados `C1`–`C6` y los artefactos de `H1`–`H3`:

```bash
python -m unittest discover -s tests -v
```
