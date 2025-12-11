# Sistema de Diagnóstico de Vibraciones

Aplicación de escritorio (Flet) que permite cargar mediciones de vibración, ejecutar diagnósticos asistidos por modelos de *machine learning*, generar reportes PDF y explorar métricas auxiliares para mantenimiento predictivo.

## Características principales
- Interfaz multipanel desarrollada en Flet (`BackUp.py` / `PROYECTO.py`).
- Motor de diagnóstico híbrido ISO + ML con modelos serializados en `IA/` y `ml_outputs/`.
- Generación de reportes en PDF, gráficos Matplotlib/Plotly y automatización de análisis FFT.
- *Pipeline* de entrenamiento reproducible (`train_pipeline.py`) con visualizaciones y exportación de métricas.
- Utilidad CLI (`Mejora.py`) para alinear nuevos datasets con el modelo de patrones y validar predicciones rápidas.

## Requisitos
Instala las dependencias base:

```bash
python -m pip install -r requirements.txt
```

## Estructura recomendada

```
Proyecto/
├── BackUp.py              # Punto de entrada principal de Flet
├── PROYECTO.py            # *Shim* retrocompatible (importa BackUp.py)
├── Mejora.py              # CLI para alinear datasets/modelos
├── train_pipeline.py      # Entrenamiento de modelos
├── IA/                    # Conjuntos de datos y modelos entrenados
├── ml_outputs/            # Artefactos generados por train_pipeline.py
├── assets/, data/, reports/, Pruebas/, ...
└── app_config.py          # Configuración centralizada
```

## Configuración
`app_config.py` expone un objeto `APP_CONFIG` que recoge rutas y parámetros clave. Puedes sobreescribir valores mediante variables de entorno:

| Variable | Descripción |
| --- | --- |
| `APP_BASE_DIR` | Carpeta raíz del proyecto. |
| `APP_DATA_DIR` | Directorio para subidas temporales de Flet (por defecto `./data`). |
| `ML_OUTPUTS_DIR` | Ubicación de artefactos de ML (`./ml_outputs`). |
| `IA_DIR` | Carpeta con datasets/modelos alineados (`./IA`). |
| `PATH_SEV_MODEL`, `PATH_SEV_KEYS` | Rutas personalizadas para el modelo de severidad. |
| `PATH_PAT_MODEL`, `PATH_PAT_KEYS` | Rutas para el modelo de patrones. |
| `ISO_A_THRESHOLD`, `ISO_B_THRESHOLD`, `ISO_C_THRESHOLD` | Umbrales ISO 20816 en mm/s. |
| `ANALYSIS_WINDOW_SECONDS`, `GRAVITY_M_S2`, `FILTER_NOTE_TEXT` | Parámetros físicos y de UI. |

Si no defines `PATH_PAT_MODEL`, se seleccionará automáticamente el `pattern_model.pkl` más reciente encontrado en `ml_outputs/`.

## Uso

### Ejecutar la aplicación

```bash
python BackUp.py
# o bien
python PROYECTO.py
```

Ambos scripts crean el directorio `data/` (configurable) y lanzan la UI de Flet.

### Alinear datasets con el modelo

```bash
python Mejora.py --model ml_outputs/<timestamp>/pattern_model.pkl --data IA/mi_dataset.csv --output IA/mi_dataset_alineado.csv
```

El comando mostrará columnas faltantes/extra y generará predicciones rápidas sobre las primeras filas.

### Entrenar un nuevo modelo

```bash
python train_pipeline.py --input IA/features_dataset_10s_grouped_balanced.csv
```

El script guardará los artefactos dentro de `ml_outputs/<timestamp>/` (incluye `best_model.pkl`, métricas, gráficos y llaves de características).

## Consejos adicionales
- Mantén `ml_outputs/` y `IA/` fuera de control de versiones pesadas (añádelos a `.gitignore` si es necesario).
- Usa `APP_DATA_DIR` para redirigir archivos temporales hacia un disco rápido.
- Si actualizas los modelos en producción, basta con apuntar las variables `PATH_*` correspondientes sin modificar el código fuente.
