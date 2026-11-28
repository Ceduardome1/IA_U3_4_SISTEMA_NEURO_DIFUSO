# ESPECIFICACIÓN DE REQUERIMIENTOS DE SOFTWARE Y EJECUCIÓN (ERS)
**Proyecto:** Diagnóstico del Consumo Eléctrico Residencial con Lógica Difusa y Pronóstico Probabilístico  
**Institución:** Tecnológico Nacional de México — Campus Culiacán (Inteligencia Artificial)  
**Versión:** 1.0 (Definitiva — Documento Único para Implementación)

---

## 1. Propósito y Alcance del Sistema

### 1.1 Propósito
Definir los requerimientos funcionales, matemáticos, arquitectónicos y de ejecución para desarrollar una aplicación local en Python que pronostique el consumo eléctrico agregado de electrodomésticos durante los siguientes 10 minutos mediante el modelo preentrenado **Chronos-Bolt Tiny**, evalúe la prioridad de revisión mediante un **sistema de inferencia difusa Sugeno de orden cero**, y emita recomendaciones de ahorro fundamentadas en publicaciones oficiales de la **Comisión Federal de Electricidad (CFE)**.

### 1.2 Alcance y Desacoplamiento CLI / GUI
El sistema opera en dos fases estrictamente desacopladas mediante persistencia en disco (`artifacts/`):
1. **Fase de Preparación e Inferencia Batch (CLI — `cli_pipeline.py`):** Descarga y configura automáticamente el modelo `amazon/chronos-bolt-tiny` y la partición `train` del dataset *Smart Home Appliance Energy Prediction*, valida la integridad cronológica, ejecuta pronósticos probabilísticos ($P_{10}, P_{50}, P_{90}$) sobre los cortes históricos obligatorios (`H1`–`H3`) y una muestra de cortes exploratorios, y persiste los resultados en `artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`.
2. **Fase de Consulta, Simulación y Visualización (GUI — `app_gui.py`):** Interfaz gráfica modular construida con librerías estándar (`Tkinter` + `Matplotlib`) que consume exclusivamente los artefactos persistidos por el CLI, permitiendo explorar cortes temporales, evaluar hábitos de uso de aparatos, visualizar en tiempo real las gráficas de activación difusa y ejecutar las pruebas controladas (`C1`–`C6`).

---

## 2. Arquitectura y Restricciones Técnicas

* **Patrón Arquitectónico:** Modelo-Vista-Controlador (**MVC**) estricto encapsulado por módulo.
* **Paradigma y Tipado:** Programación Orientada a Objetos (**POO**) basada en clases con anotaciones de tipo estrictas (`from typing import ...`) en todas las firmas de métodos, funciones y atributos.
* **Stack Tecnológico:** Python 3.10+ utilizando librerías base y científicas estándar (`numpy`, `pandas`, `matplotlib`, `tkinter`), además de `torch`, `chronos-forecasting` y `datasets` / `huggingface_hub` exclusivamente en la capa de adquisición/inferencia del modelo preentrenado. No utilizar librerías externas de lógica difusa (`scikit-fuzzy`); implementar el motor Sugeno en Python/NumPy puro para garantizar transparencia matemática y trazabilidad completa.

### 2.1 Estructura de Directorios Obligatoria
```text
diagnostico_consumo_difuso/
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
├── cli_pipeline.py                       # Entrypoint CLI (descarga, procesamiento y generación de artifacts)
├── app_gui.py                            # Entrypoint GUI (consulta y visualización sobre artifacts)
├── requirements.txt
└── README.md
```

---

## 3. Especificación Matemática y Lógica

### 3.1 Pronóstico y Consumo Habitual (Referencia)
* **Datos de entrada:** Partición `train` de *Smart Home Appliance Energy Prediction* (`date` en formato timestamp cada 10 minutos, `Appliances` en Wh).
* **Ventana de contexto:** Para un instante de corte $t$, extraer exactamente las **144 lecturas consecutivas** previas $[t - 1430\text{ min}, \dots, t]$ (24 horas) y pasarlas a `amazon/chronos-bolt-tiny` para predecir el intervalo objetivo $t + 10\text{ min}$ obteniendo los cuantiles $P_{10}$, $P_{50}$ (pronóstico central) y $P_{90}$.
* **Consumo habitual ($\text{referencia}$):** Mediana de las lecturas reales registradas en la **misma hora y minuto exactos de $t + 10\text{ min}$** durante los **14 días naturales anteriores** (14 muestras diarias).
* **Evaluación post-diagnóstico:** La lectura real de $t + 10\text{ min}$ se oculta durante el cálculo difuso y se revela posteriormente para calcular:
  * Error absoluto de Chronos: $\text{AE}_{\text{Chronos}} = |P_{50} - y_{\text{real}}|$
  * Error absoluto de persistencia (última lectura en $t$): $\text{AE}_{\text{Base}} = |y_t - y_{\text{real}}|$

### 3.2 Variables de Entrada al Sistema Difuso
$$\text{Exceso (\%)} = \max\left(0,\; \frac{P_{50} - \text{referencia}}{\text{referencia}} \times 100\right)$$

$$\text{Amplitud relativa (\%)} = \frac{P_{90} - P_{10}}{\text{referencia}} \times 100$$

*(Nota de saturación: Para valores de entrada superiores a $100\%$, las funciones de pertenencia de los extremos superiores `alto` y `amplia` mantienen grado de pertenencia $\mu = 1.0$).*

### 3.3 Funciones de Pertenencia (Sugeno Orden Cero)
Se definen 3 conjuntos difusos por entrada con funciones trapezoidales en los extremos y triangulares en el centro, garantizando cobertura completa en $[0, \infty)$ y traslape controlado:

1. **Entrada 1 — Exceso de consumo (%):**
   * `bajo`: Trapezoidal $\text{trapmf}(0, 0, 15, 35)$
   * `medio`: Triangular $\text{trimf}(20, 45, 70)$
   * `alto`: Trapezoidal $\text{trapmf}(55, 75, 100, \infty)$ (saturación en $1.0$ para $x \ge 75$)

2. **Entrada 2 — Amplitud relativa de la banda (%):**
   * `estrecha`: Trapezoidal $\text{trapmf}(0, 0, 25, 50)$
   * `media`: Triangular $\text{trimf}(35, 60, 85)$
   * `amplia`: Trapezoidal $\text{trapmf}(70, 90, 100, \infty)$ (saturación en $1.0$ para $y \ge 90$)

### 3.4 Matriz de 9 Reglas de Sugeno de Orden Cero
Criterio de diseño: Al incrementarse el exceso aumenta la prioridad de revisión; al ensancharse la banda predictiva (mayor incertidumbre), la prioridad sube moderadamente por precaución ante picos ocultos.

| Regla | Exceso | Amplitud de Banda | Constante de Salida ($z_i$) | Justificación |
| :--- | :--- | :--- | :---: | :--- |
| **R1** | `bajo` | `estrecha` | **10** | Consumo dentro de lo habitual y alta certeza. |
| **R2** | `bajo` | `media` | **20** | Sin exceso relevante, ligera variabilidad esperada. |
| **R3** | `bajo` | `amplia` | **35** | Sin exceso central, pero alta incertidumbre sugiere vigilancia preventiva. |
| **R4** | `medio` | `estrecha` | **45** | Incremento moderado confirmado con banda estrecha. |
| **R5** | `medio` | `media` | **55** | Incremento moderado con incertidumbre intermedia. |
| **R6** | `medio` | `amplia` | **70** | Incremento moderado con riesgo de pico alto por banda amplia. |
| **R7** | `alto` | `estrecha` | **80** | Exceso severo confirmado con alta certeza. |
| **R8** | `alto` | `media` | **90** | Exceso severo con variabilidad considerable. |
| **R9** | `alto` | `amplia` | **100** | Máxima prioridad: exceso crítico e incertidumbre extrema. |

* **Operador de conjunción (AND):** Mínimo: $w_i = \min(\mu_{\text{exceso}, i}(x),\; \mu_{\text{amplitud}, i}(y))$.
* **Desfusificación (Promedio Ponderado):**
  $$\text{Prioridad} = \frac{\sum_{i=1}^{9} w_i \cdot z_i}{\sum_{i=1}^{9} w_i} \in [0, 100]$$
* **Escala de Interpretación:**
  * **Baja:** $[0, 39.99]$
  * **Media:** $[40.00, 69.99]$
  * **Alta:** $[70.00, 100.00]$

### 3.5 Módulo Desacoplado de Recomendaciones CFE
Opera de forma independiente al consumo agregado solicitando hechos observables del usuario (con soporte explícito para el valor `"Desconocido"`):

| ID | Equipo / Hábito | Entradas Requeridas | Antecedente y Activación ($\mu \in [0, 1]$) | Acción Recomendada | Fuente CFE y Origen de Umbrales |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CFE-01** *(Gradual)* | Aire Acondicionado (A/A) | `aa_encendido` (`Sí`/`No`/`Desconocido`), `aa_temp_c` (`float` o `None`) | Si `aa_encendido == "Sí"` y `aa_temp_c < 24.0`:<br>$\mu = \min\left(1.0,\; \max\left(0.0,\; \frac{24.0 - T}{6.0}\right)\right)$ *(máxima en $\le 18^\circ\text{C}$)* | Ajustar el termostato del aire acondicionado a $24\text{--}25\,^\circ\text{C}$ y mantener puertas/ventanas cerradas. | *Somos más que ahorro* (Sección Aire Acondicionado). Umbral $24^\circ\text{C}$ de CFE; rampa $6^\circ\text{C}$ definida por el equipo. |
| **CFE-02** *(Booleana)* | Iluminación | `luces_encendidas` (`Sí`/`No`/`Desconocido`), `habitacion_vacia` (`Sí`/`No`/`Desconocido`) | Si `luces_encendidas == "Sí"` y `habitacion_vacia == "Sí"` $\rightarrow \mu = 1.0$ | Apagar luminarias en habitaciones desocupadas y aprovechar la luz natural. | *Somos más que ahorro* (Sección Iluminación). Condición cualitativa de CFE. |
| **CFE-03** *(Booleana)* | Aparatos electrónicos (*stand-by*) | `electronicos_standby` (`Sí`/`No`/`Desconocido`) | Si `electronicos_standby == "Sí"` $\rightarrow \mu = 1.0$ | Desconectar televisores, consolas y cargadores sin uso activo o utilizar multicontactos con interruptor. | *Somos más que ahorro* (Aparatos electrónicos) y *¡Y se hizo la luz!* (p. 110). Condición de CFE. |
| **CFE-04** *(Booleana)* | Planchado / Resistencias térmicas | `plancha_horario_pico` (`Sí`/`No`/`Desconocido`) | Si `plancha_horario_pico == "Sí"` $\rightarrow \mu = 1.0$ | Evitar planchar en horario pico vespertino; acumular prendas para una sola sesión y desconectar antes de terminar. | *¡Y se hizo la luz!* (p. 111). Condición cualitativa de CFE. |

* **Manejo de Datos Desconocidos:** Si alguna entrada requerida por una regla es `"Desconocido"` (o `None` en temperatura cuando el A/A está encendido), la regla no se activa y se agrega a la lista `datos_por_confirmar` un mensaje indicando exactamente qué hecho debe verificar el usuario.
* **Criterio de Ordenamiento:** Las recomendaciones activas se ordenan de forma descendente por grado de activación $\mu$; en caso de empate, se ordenan por jerarquía de impacto energético: `CFE-01 > CFE-04 > CFE-03 > CFE-02`.

---

## 4. Validaciones Obligatorias y Manejo de Errores

1. **Datos faltantes o nulos:** Detectar valores `NaN` o nulos en `date` o `Appliances` durante el procesamiento CLI; reportar registros afectados y validar continuidad estricta de 10 minutos (`delta == 600s`).
2. **Historial inexistente o insuficiente:** Si un corte solicitado no cuenta con 144 lecturas consecutivas previas o carece de las 14 muestras históricas en la franja objetivo, informar explícitamente *"Historial insuficiente para calcular pronóstico/referencia"* sin abortar la aplicación.
3. **Referencia faltante o igual a cero (Caso C5):** Mostrar los valores pronosticados ($P_{10}, P_{50}, P_{90}$) e informar que la prioridad queda sin calcular debido a ausencia o nulidad de referencia.
4. **Modelo o artefactos inexistentes:**
   * En `cli_pipeline.py`: Si el modelo `amazon/chronos-bolt-tiny` o el dataset no existen en caché local, descargarlos y configurarlos automáticamente; si no hay conexión y no existen localmente, emitir un mensaje descriptivo de error.
   * En `app_gui.py`: Validar al arrancar que existan `artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`. Si faltan, desplegar un cuadro de diálogo (`messagebox.showerror`) indicando que debe ejecutarse primero `python cli_pipeline.py`.

---

## 5. Casos de Prueba Obligatorios

### 5.1 Pruebas Históricas (`H1`–`H3`)
Evaluar en la partición `train` (si un corte no cumple las 144 lecturas continuas o los 14 días previos en la franja objetivo, avanzar al siguiente corte válido y registrar el desplazamiento en el log y en el JSON):

| Caso | Última Lectura Disponible ($t$) | Lectura Objetivo ($t+10\text{ min}$) |
| :--- | :--- | :--- |
| **H1. Mañana** | `15/02/2016 06:50` | `15/02/2016 07:00` |
| **H2. Mediodía** | `15/03/2016 13:50` | `15/03/2016 14:00` |
| **H3. Tarde** | `15/04/2016 18:40` | `15/04/2016 18:50` |

### 5.2 Pruebas Controladas (`C1`–`C6`)
| Caso | $P_{10} / P_{50} / P_{90}$ (Wh) | Referencia (Wh) | Entradas Difusas | Hechos CFE de Prueba | Salida Esperada |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **C1. Consumo habitual** | `56 / 80 / 104` | `80` | Exceso: `0%`, Amplitud: `60%` | Todos `"No"` | R2 ($w=1.0, z=20$) $\rightarrow$ Prioridad **20.00 (Baja)**. Sin alertas CFE. |
| **C2. Exceso** | `96 / 120 / 144` | `80` | Exceso: `50%`, Amplitud: `60%` | `aa_encendido="Sí"`, `aa_temp_c=21.0`, `electronicos_standby="Sí"` | R5 ($w=0.8, z=55$) $\rightarrow$ Prioridad **55.00 (Media)**. Activa `CFE-03` ($\mu=1.0$) y `CFE-01` ($\mu=0.5$). |
| **C3. Exceso y banda amplia** | `96 / 144 / 176` | `80` | Exceso: `80%`, Amplitud: `100%` | `luces_encendidas="Sí"`, `habitacion_vacia="Sí"` | R9 ($w=1.0, z=100$) $\rightarrow$ Prioridad **100.00 (Alta)**. Activa `CFE-02` ($\mu=1.0$). |
| **C4. Dato desconocido** | `96 / 120 / 144` | `80` | Exceso: `50%`, Amplitud: `60%` | Igual a C2, pero `aa_temp_c="Desconocido"` | Prioridad **55.00 (Media)** idéntica a C2; `CFE-01` no dispara y solicita confirmar temperatura del A/A. |
| **C5. Sin referencia** | `96 / 120 / 144` | `None` / `0` | N/A | Cualquiera | Muestra $P_{10}=96, P_{50}=120, P_{90}=144$ Wh e indica que falta referencia para calcular prioridad. |
| **C6. Traslape (Manual)** | `72 / 100 / 104` | `80` | Exceso: `25%`, Amplitud: `40%` | Todos `"No"` | Activa **4 reglas** (R1: $0.40$, R2: $0.20$, R4: $0.20$, R5: $0.20$) $\rightarrow$ Prioridad **28.00 (Baja)**. |

---

## 6. Directrices de Ejecución, Despliegue y Verificación (Para el Agente)

1. **Integridad del Código:** Prohibido dejar funciones vacías (`pass`), `TODOs`, datos simulados en los casos históricos (`H1`–`H3`) o dependencias innecesarias. Todo método y función debe contar con anotaciones de tipo estrictas (`typing`).
2. **Motor Sugeno Trazable (`src/models/sugeno_engine.py`):** Exponer en su estructura de respuesta: grados de pertenencia de cada término lingüístico, lista de reglas activadas con su fuerza $w_i$ y constante $z_i$, numerador, denominador, prioridad final redondeada a 2 decimales y categoría (`Baja`, `Media`, `Alta`).
3. **Ejecución Batch en `cli_pipeline.py`:**
   * Descargar y configurar automáticamente `amazon/chronos-bolt-tiny` y la partición `train` del dataset *Smart Home Appliance Energy Prediction*.
   * Ejecutar y persistir en `artifacts/resultados_cache.json` tanto los cortes obligatorios `H1`–`H3` como un conjunto amplio de cortes válidos distribuidos a lo largo del dataset (por ejemplo, cada 6 horas en las fechas válidas) para que el selector temporal de la GUI permita explorar múltiples fechas y horarios de forma instantánea y offline.
   * Soportar argumentos opcionales por consola (`--corte "YYYY-MM-DD HH:MM"` y `--force`).
4. **Vistas Modulares en `app_gui.py`:**
   * `MainWindow`: Menú principal que despliega ventanas independientes (`Toplevel`) para cada módulo.
   * `ExplorerWindow`: Selector de cortes disponibles en caché, controles interactivos para hábitos CFE (`Sí`, `No`, `Desconocido` y temperatura numérica/desconocida para el A/A), panel de traza completa y **gráfica embebida de Matplotlib con dos subgráficas mostrando las funciones de pertenencia de Exceso y Amplitud con líneas verticales punteadas y puntos marcados sobre los grados de activación ($\mu$) de la consulta actual**.
   * `HistoricalWindow`: Tabla y gráfica comparativa de `H1`–`H3` ($P_{10}, P_{50}, P_{90}$, consumo habitual, lectura real, $\text{AE}_{\text{Chronos}}$ vs $\text{AE}_{\text{Base}}$, prioridad Sugeno y notas de desplazamiento de corte si ocurrieron).
   * `ControlledWindow`: Ejecución directa de `C1`–`C6`, mostrando la comparación `C2` vs `C4`, el manejo de `C5` y el desglose matemático paso a paso del traslape `C6` (`28.00`).
5. **Documentación y Verificación Obligatoria:**
   * Generar `requirements.txt` y `README.md` con instrucciones de instalación y ejecución.
   * Ejecutar `python cli_pipeline.py` en terminal para descargar modelo/datos reales y generar `artifacts/historico_procesado.csv` y `artifacts/resultados_cache.json`.
   * Ejecutar pruebas automatizadas sobre `sugeno_engine.py` y `cfe_rules_engine.py` verificando que `C1 = 20.00`, `C2 = 55.00`, `C3 = 100.00`, `C4 = 55.00` (con aviso de dato desconocido en `CFE-01`), `C5` maneje referencia nula y `C6 = 28.00`, reportando al finalizar los resultados obtenidos en `H1`–`H3` y `C1`–`C6`.