# 🎧 AI Stem-Mixer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Demucs%20htdemucs-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://github.com/facebookresearch/demucs)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-GPU%20Intel-0071C5?style=flat-square&logo=intel&logoColor=white)](https://docs.openvino.ai/)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Tkinter](https://img.shields.io/badge/GUI-Tkinter-2563EB?style=flat-square)](https://docs.python.org/3/library/tkinter.html)
[![Plataforma](https://img.shields.io/badge/Plataforma-Escritorio%20local-6366F1?style=flat-square)](https://github.com/kiramman-mp3/ai-stem-mixer/releases)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-16A34A?style=flat-square)](LICENSE)

**AI Stem-Mixer** es un DJ automático que funciona por completo en tu equipo: analiza tu música local (`MP3`, `FLAC`, `WAV`), separa cada canción en voz, batería, bajo y resto de instrumentos con Demucs, ordena las canciones para que encajen en tempo y tono, y las une con transiciones de DJ hechas a partir de esas pistas separadas. Está pensado para quien quiere una sesión continua con su propia música sin servicios de streaming, y para quien quiere ver cómo se construye un motor de mezcla de audio de principio a fin.

Es un proyecto personal de portafolio sobre procesamiento digital de audio (DSP) y aprendizaje automático aplicado a la música. Combina una interfaz gráfica guiada para cualquier persona con una línea de comandos (`CLI`) para automatizar.

> [!TIP]
> Forma más rápida de verlo funcionar:
> ```powershell
> git clone https://github.com/kiramman-mp3/ai-stem-mixer.git
> cd ai-stem-mixer
> pip install -r requirements.txt
> python -m src.main gui
> ```
> La primera vez se abre un tutorial que te lleva paso a paso.

---

## 📖 Descripción

### ¿Qué problema resuelve?
Unir canciones con un simple fundido provoca choques de graves, voces encima de voces, baterías desfasadas y saltos bruscos de tono o volumen. Un DJ evita eso eligiendo el orden, cuadrando el tempo y quitando o metiendo el bajo, la voz o la batería en el momento justo. AI Stem-Mixer automatiza ese trabajo y además mide cada transición para avisar de las que no salen bien.

### ¿Qué hace?
1. Escanea una carpeta de música y calcula el hash `SHA-256` de cada archivo para no repetir trabajo.
2. Mide el BPM exacto (sobre la rejilla de beats, normalizado a `70-165 BPM`), compases, frases, energía, tonalidad Camelot y presencia de voz, y lo guarda en `data/library.db`.
3. Separa cada canción en 4 stems (`vocals`, `drums`, `bass`, `other`) con `htdemucs`, en `CUDA`, `MPS`, GPU Intel con OpenVINO o `CPU`, y los guarda en `data/stems_cache/`.
4. Ordena la sesión con un grafo ponderado (vecino más cercano multi-inicio y mejora `2-opt`) que premia la compatibilidad Camelot, la continuidad de BPM y una curva de energía suave.
5. Renderiza la sesión en streaming (solo 2 canciones en memoria) con una de cinco estrategias por transición, beatmatching medido sobre los bombos, *time-stretch* Rubber Band y limitador maestro con anticipación (techo de −1 dBFS).
6. Mide cada transición (pico, limitador, saltos en los bordes, bajones dentro del cruce, graves acumulados y desfase de bombos) y avisa de las que no cumplen.
7. Deja escuchar la sesión en la app, guardarla en `WAV`/`FLAC` o llevarla a Rekordbox (XML) o Serato (copias etiquetadas).

### ¿Para quién está pensado?
Para personas con música local que quieran una sesión continua sin saber de DJ (la interfaz guiada y los ajustes por defecto bastan), para DJs que quieran preparar el orden y los cues antes de abrir Rekordbox o Serato, y para estudiantes de DSP o aprendizaje automático que quieran un ejemplo completo y medido.

---

## 📸 Capturas

| | |
| :---: | :---: |
| <img width="420" src="docs/capturas/01-inicio.png" alt="Inicio con los cuatro pasos"> | <img width="420" src="docs/capturas/07-tutorial.png" alt="Tutorial guiado"> |
| <sub>Inicio: los cuatro pasos con su estado y un botón que lleva al siguiente.</sub> | <sub>Tutorial del primer inicio: resalta el botón que toca usar y explica qué hace.</sub> |
| <img width="420" src="docs/capturas/02-tu-musica.png" alt="Paso 1, tu música"> | <img width="420" src="docs/capturas/03-preparar-mezcla.png" alt="Paso 2, preparar la mezcla"> |
| <sub>Paso 1: carpeta de música y estado de cada canción, con tempo y tono en lenguaje sencillo.</sub> | <sub>Paso 2: orden propuesto y tipo de transición de cada pareja, con su explicación.</sub> |
| <img width="420" src="docs/capturas/04-escuchar.png" alt="Paso 3, escuchar"> | <img width="420" src="docs/capturas/05-exportar.png" alt="Paso 4, exportar"> |
| <sub>Paso 3: doble deck y onda de la sesión con las transiciones marcadas en morado.</sub> | <sub>Paso 4: guardar como audio o llevar a Rekordbox o Serato.</sub> |
| <img width="420" src="docs/capturas/06-ajustes.png" alt="Ajustes"> | <img width="420" src="docs/capturas/monitor-red-neuronal.png" alt="Monitor de redes neuronales"> |
| <sub>Ajustes: opciones con valores recomendados que se guardan solas.</sub> | <sub>Monitor: arquitectura de Demucs, sugerencia de `DeepDJTransitionNet`, uso de CPU/RAM/GPU y VU por stem.</sub> |

Capturas generadas con la app en local y una biblioteca sintética de ejemplo (`Demo Artist`, `Sample Band`), sin datos reales.

---

## ✨ Características

* **Análisis musical offline y persistente**: detecta BPM exacto (regresión sobre la rejilla de beats en lugar del tempo cuantizado de `librosa`), *beatgrid*, *downbeats* (el 1 de cada compás, estimado por los ataques de bombo y los cambios de armonía, no el primer beat detectado), límites de frase de 8 compases, energía RMS y código Camelot (`1A`-`12B`) en `SQLite`. La tonalidad se estima votando por tramos sobre la parte armónica (HPSS) con el perfil `edma`, elegido midiendo frente a GiantSteps+ y una referencia de la biblioteca; `set-key` la corrige a mano y esa corrección no se pisa al reanalizar.
* **Separación de stems con caché por hash**: ejecuta `htdemucs` en lote con normalización conjunta para preservar el balance original y omite pistas ya procesadas.
* **Aceleración en GPU Intel con OpenVINO**: en equipos sin NVIDIA, `openvino-gpu` ejecuta la red de Demucs en la GPU integrada (Intel Arc) y deja el STFT en la CPU, porque OpenVINO no admite números complejos. En un Core Ultra 9 285H separa 40 s de audio en 2,4 s frente a 31,6 s en CPU, con stems equivalentes (43-56 dB de SNR frente a PyTorch). Se elige sola con `auto` si hay GPU Intel.
* **Secuenciación armónica por grafo**: construye el orden óptimo minimizando saltos de BPM, disonancias en la Rueda de Camelot y cambios bruscos en la curva de energía (`1-10`).
* **Beatmatching medido sobre el audio**: dentro de cada ventana de cruce se busca el factor de tempo (±0,8 %) y la fase (±medio beat) que alinean los bombos de A y B, y se estira con el motor R2 de Rubber Band, que respeta la temporización. Se usan los bombos y no todos los golpes porque hi-hats y cajas siguen patrones distintos en cada género (dembow, trap) y engañan a la correlación. Seis de ocho pares difíciles de la biblioteca de prueba quedan por debajo de 20 ms a 16 compases.
* **Cinco estrategias de transición por stems**: unas reglas explícitas, iguales en la CLI y en la GUI, seleccionan y ejecutan `bass_swap`, `acapella_out`, `stem_swap`, `filter_sweep` o `drum_roll_cut`, aplicando *Hot Cues* en momentos destacados, filtros Butterworth continuos sin clics (`scipy.signal.sosfilt`), *ducking* vocal reactivo y excepción armónica. Los fundidos son de potencia constante y un ajuste de ganancia mantiene cada compás del cruce al nivel de un crossfade ideal entre A y B (como mucho +3 dB).
* **Transiciones de longitud configurable**: 4, 8, 16 o 32 compases (`--transition-bars` o el selector de la GUI); por defecto 16, con el intercambio de bajo en el golpe del compás 17.
* **Métricas objetivas de calidad**: cada transición se mide sobre el audio real y los avisos se muestran en la CLI, en la GUI y opcionalmente en un informe JSON (`--quality-report`).
* **Calidad de estudio y bajo consumo de RAM**: calibra las ganancias de los stems contra el archivo original (`fit_stem_gains` cacheado en `SQLite`), reproduce el maestro original en los cuerpos y escribe el archivo final en streaming procesando solo 2 pistas simultáneamente.
* **Interfaz guiada en cuatro pasos**: `Tu música`, `Preparar la mezcla`, `Escuchar` y `Exportar`, cada uno en su página, con el siguiente paso resaltado en el menú y un botón en el inicio que lleva a él. Los términos técnicos se muestran en lenguaje sencillo («Intercambio de bajos», «La menor», «Gráfica Intel (rápido)»).
* **Tutorial guiado en el primer inicio**: siete pasos que resaltan el botón o la zona que hay que usar y explican qué hace; se puede repetir desde Ajustes o con `¿Cómo se usa?`.
* **Pestaña de Ajustes que se guarda sola**: con qué preparar las canciones (solo aparecen las opciones que funcionan en el equipo), calidad de la separación, duración de las transiciones y si la IA elige; todo persiste en `data/settings.json`.
* **Interfaz nítida en pantallas con escalado**: el proceso se declara *DPI-aware* en Windows y todas las medidas se escalan con los DPI reales, así que no se ve borrosa al 125 % o 150 %.
* **Reproductor con doble deck**: portadas embebidas (`FLAC`/`MP3`), waveform interactivo con las transiciones resaltadas, `Play/Pause`, saltos de ±15 s, salto a la siguiente transición, volumen, reordenamiento manual y previsualización de un cruce.
* **Ventana dedicada de monitoreo neuronal**: visualiza en tiempo real la arquitectura `htdemucs`, gráficos de uso de `CPU`, `RAM` y `GPU` (`VRAM`), medidores VU reales por stem y la sugerencia de `DeepDJTransitionNet`.
* **Red entrenada con transiciones reales**: `train-brain` (o el botón `Entrenar DeepDJNet` del monitor) renderiza las cuatro estrategias largas en pares de tu biblioteca, las puntúa y ajusta la red; solo puede decidir si gana a las reglas en pares cuyas canciones no oyó. Con 107 pares de la biblioteca de prueba todavía no gana (0,450 frente a 0,456), así que deciden las reglas.
* **Exportación a Rekordbox**: BPM, rejilla, tonalidad, cuatro Hot Cues (intro, mix in, mix out, outro) y la playlist ordenada en un XML importable.
* **Exportación a Serato sin tocar la biblioteca**: copia las canciones `FLAC`/`MP3` a una carpeta nueva, numeradas en el orden del set, y escribe solo en las copias los Hot Cues y la rejilla en el formato de etiquetas de Serato.
* **Limpieza de archivos regenerables**: las previsualizaciones de la GUI van a una carpeta temporal que se vacía al cerrar, y `clean` borra las antiguas y los stems huérfanos.

---

## 🛠️ Tecnologías Utilizadas

* **Interfaz gráfica**: `tkinter`, `ttk`, `Pillow`, `ctypes` (DPI en Windows)
* **Audio DSP y análisis musical**: `librosa`, `scipy`, `numpy`, `soundfile`, `pedalboard`, `pyrubberband`, `mutagen` (etiquetas de Serato)
* **Separación de fuentes (ML)**: `demucs` (`htdemucs`), `torch`, `torchaudio`
* **Aceleración**: `openvino` (GPU Intel Arc o CPU) para la red de Demucs
* **Reproducción y telemetría**: `sounddevice`, `psutil`
* **Base de datos y CLI**: `sqlite3`, `argparse`, ajustes en `JSON`
* **Pruebas y calidad de código**: `unittest` (compatible con `pytest`), `flake8`
* **Despliegue**: aplicación de escritorio publicada como release de GitHub; no usa servidor

---

## 🏗️ Arquitectura

```mermaid
graph TD
    A["Carpeta local (MP3/FLAC/WAV)"] --> B["analyzer.py (BPM, Camelot, frases)"]
    B --> C[("SQLite data/library.db")]
    C --> D["separator.py (Demucs htdemucs)"]
    O["openvino_demucs.py (red en GPU Intel)"] -.-> D
    D --> E["data/stems_cache/<hash>/"]
    C --> F["sequencer.py (grafo Camelot + BPM + energía)"]
    E --> G["mixer.py (StemMixer en streaming)"]
    F --> G
    T["transitions.py (reglas + 5 estrategias)"] --> G
    U["cues.py (cues + fase por bombos)"] --> G
    V["dsp.py (tempo, filtros, limitador)"] --> T
    N["dj_brain.py (DeepDJTransitionNet)"] -.-> T
    G --> Q["quality.py (métricas por transición)"]
    G --> H["Sesión WAV/FLAC"]
    H --> I["player.py (sounddevice)"]
    C --> R["rekordbox.py / serato.py (exportación)"]
    I --> J["gui.py + gui_layout.py + gui_tutorial.py"]
    S["settings.py (data/settings.json)"] --> J
    G --> K["main.py (CLI)"]
```

El trabajo pesado (análisis y separación) se hace una sola vez y queda guardado por hash; mezclar, escuchar y exportar después es rápido. Las reglas de `transitions.py` deciden cada transición; la red de `dj_brain.py` solo decide si se activa y ha demostrado ganar a las reglas (línea discontinua).

---

## 📁 Estructura del Proyecto

```bash
ai-stem-mixer/
├── .flake8                  # Estilo (max-line-length = 100)
├── .gitignore               # Excluye data/, audios, cachés y entornos virtuales
├── LICENSE                  # Licencia MIT
├── MASTER_PROMPT.md         # Especificación original del proyecto
├── CONTEXTO.md              # Resumen del proyecto para orientarse rápido
├── VERSION                  # Versión actual (cuatro números)
├── README.md                # Este documento
├── roadmap.md               # Pendientes detallados, resultados medidos y su motivo
├── requirements.txt         # Dependencias de ejecución
├── requirements-dev.txt     # Dependencias de desarrollo (flake8, pytest)
├── requirements-intel.txt   # Opcional: OpenVINO para la GPU Intel
├── .github/workflows/ci.yml # CI: flake8 y pytest en cada push y PR
├── docs/capturas/           # Capturas de la GUI con biblioteca sintética
├── scripts/
│   ├── measure_library.py   # Mide las 4 estrategias en pares fijos (JSON antes/después)
│   ├── fetch_giantsteps.py  # Descarga GiantSteps+ (tonalidades y audio) con MD5
│   └── evaluate_keys.py     # Compara métodos de tonalidad (MIREX) frente a una referencia
├── src/
│   ├── __init__.py          # Versión del paquete (lee VERSION)
│   ├── config.py            # Rutas, constantes DSP y parámetros de Demucs
│   ├── db.py                # Esquema SQLite, migraciones y acceso
│   ├── analyzer.py          # Ingesta, BPM, Camelot, intro/outro y frases
│   ├── key_detection.py     # Perfiles de tonalidad, Camelot, votación por segmentos y MIREX
│   ├── separator.py         # Separación Demucs y normalización conjunta
│   ├── openvino_demucs.py   # Red de Demucs en OpenVINO con STFT en CPU
│   ├── sequencer.py         # Orden de la sesión por grafo Camelot/BPM/energía
│   ├── mixer.py             # StemMixer: render en streaming y bus master
│   ├── transitions.py       # Reglas de elección y render de las 5 estrategias
│   ├── cues.py              # Cues de entrada/salida y alineación de fase
│   ├── dsp.py               # Time-stretch, filtros, fundidos, eco y limitador
│   ├── quality.py           # Métricas objetivas de cada transición
│   ├── dj_brain.py          # DeepDJTransitionNet (PyTorch) y su validación
│   ├── brain_training.py    # Entrenamiento con transiciones reales medidas
│   ├── rekordbox.py         # Exportación a Rekordbox XML
│   ├── serato.py            # Copias con cues y rejilla en etiquetas de Serato
│   ├── housekeeping.py      # Previsualizaciones temporales y limpieza
│   ├── main.py              # CLI (scan, build-mix, set-bpm, upgrade-analysis, train-brain, export-*...)
│   ├── player.py            # Reproductor con hilo lector y búfer (Play/Pause/Seek)
│   ├── artwork.py           # Portadas FLAC/MP3 y vinilo de reserva
│   ├── settings.py          # Ajustes guardados entre sesiones (data/settings.json)
│   ├── gui.py               # Ventana: estado, eventos, render y reproducción
│   ├── gui_layout.py        # Páginas, menú lateral y componentes de la interfaz
│   ├── gui_tutorial.py      # Tutorial guiado que resalta cada paso
│   ├── gui_text.py          # Nombres sencillos de estrategias, tonos y opciones
│   ├── gui_helpers.py       # Helpers sin Tkinter (timeline, VU, plan)
│   ├── gui_theme.py         # Paleta de colores y fuentes
│   └── nn_monitor.py        # Ventana con gráficos de las redes y VU por stem
└── tests/
    ├── test_analyzer.py     # Análisis DSP, Camelot y BPM con pista
    ├── test_artwork.py      # Portadas y vinilo de reserva
    ├── test_brain_training.py # Entrenamiento con datos reales y su validación
    ├── test_db.py           # Persistencia SQLite y caché de ganancias
    ├── test_dj_brain.py     # Arquitectura, gradientes y verificación de la red
    ├── test_dsp_ducking.py  # Ducking de B relativo a la mezcla de A
    ├── test_gui.py          # Helpers de GUI, timeline y VU reales
    ├── test_gui_app.py      # Humo de la ventana: páginas, ajustes y tutorial
    ├── test_gui_text.py     # Nombres sencillos de la interfaz
    ├── test_housekeeping.py # Limpieza y comando clean
    ├── test_key_detection.py # Perfiles, nombres, Camelot y puntuación MIREX
    ├── test_key_scripts.py  # Etiquetas de GiantSteps y extracción segura de zips
    ├── test_main.py         # Subcomandos de la CLI
    ├── test_measure_library.py # Resumen del script de medición
    ├── test_mixer.py        # DSP, 5 estrategias y render de extremo a extremo
    ├── test_openvino_demucs.py # El modelo partido y OpenVINO igualan a PyTorch
    ├── test_player.py       # Búfer del lector, seek, mono, fin de archivo y waveform
    ├── test_quality.py      # Métricas de calidad y fase por bombos
    ├── test_rekordbox.py    # Exportación a Rekordbox XML
    ├── test_separator.py    # Separación, caché y normalización conjunta
    ├── test_sequencer.py    # Camelot, BPM y curva de energía
    ├── test_serato.py       # Formato Serato y originales intactos
    └── test_settings.py     # Ajustes: valores por defecto, guardado y archivo dañado
```

---

## 💻 Requisitos del Sistema

* **Python**: `3.10+` (probado con `Python 3.13.17` en Windows 11).
* **Hardware**: CPU multinúcleo y unos 200 MB de disco por canción para los stems (unos 20 GB por cada 100 canciones; medido con 25 canciones: 4,9 GB). Para separar más rápido: GPU NVIDIA con `CUDA`, Apple Silicon con `MPS` o GPU Intel (Arc o integrada de Core Ultra) con `openvino-gpu`.
* **Opcional**: `ffmpeg` en el `PATH` para algunos `MP3`; `rubberband` CLI no hace falta porque `pedalboard` lo integra. Si ningún motor de *time-stretch* funciona, el render se detiene con un mensaje claro en lugar de cambiar el tono.
* **Solo para producción**: nada más. La app no tiene servidor ni base de datos externa; todo queda en `data/`.

---

## 🚀 Instalación y Configuración

1. Clona el repositorio y entra en la carpeta:
   ```powershell
   git clone https://github.com/kiramman-mp3/ai-stem-mixer.git
   cd ai-stem-mixer
   ```

2. Crea y activa un entorno virtual:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Instala las dependencias (añade `requirements-dev.txt` para pruebas y linter):
   ```powershell
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```
   Para acelerar Demucs en una GPU Intel (Arc) con OpenVINO, instala también las dependencias opcionales:
   ```powershell
   pip install -r requirements-intel.txt
   ```

4. No hay variables de entorno ni claves API: todo funciona en local. Lo que genera la app (`data/library.db`, `data/stems_cache/`, `data/settings.json`, `data/openvino/`, `data/dj_brain.pt`) está excluido en `.gitignore`. Si algún día añades secretos, nunca se guardan en el repositorio.

5. Si analizaste tu biblioteca con una versión anterior, corrige los BPM guardados sin volver a analizar el audio:
   ```powershell
   python -m src.main refine-bpm
   ```

---

## ▶️ Uso y Ejecución

### Interfaz gráfica (uso normal)
```powershell
python -m src.main gui
```
La ventana sigue cuatro pasos y el tutorial del primer inicio los recorre:

1. **Tu música**: `Elegir carpeta…` y `Analizar y preparar`. La primera vez tarda (unos segundos por canción con GPU, más en CPU); después queda guardado.
2. **Preparar la mezcla**: revisa el orden (`▲ Subir`, `▼ Bajar`, `Orden automático`), elige el tipo de transición de cada pareja y escúchala con `▶ Escuchar esta transición`.
3. **Escuchar**: `Crear la mezcla y escuchar` lleva al reproductor; haz clic en la onda para saltar.
4. **Exportar**: guarda la sesión en `WAV`/`FLAC` o llévala a Rekordbox o Serato.

En **Ajustes** se elige con qué preparar las canciones, la calidad, la duración de las transiciones y si decide la IA; en `Avanzado` están el monitor de redes, el tutorial y el registro técnico.

### Línea de comandos (desarrollo y automatización)

| Comando | Qué hace |
| :--- | :--- |
| `python -m src.main scan <carpeta>` | Analiza la carpeta, guarda los metadatos en `SQLite` y separa los 4 stems. |
| `python -m src.main scan <carpeta> --skip-stems` | Solo analiza, sin Demucs. |
| `python -m src.main scan <carpeta> --device openvino-gpu` | Separa en la GPU Intel (la primera vez convierte la red y la guarda en `data/openvino/`). |
| `python -m src.main status` | Lista las pistas, su BPM, Camelot y si tienen stems. |
| `python -m src.main build-mix <salida.wav>` | Ordena, exporta la sesión en `.wav` o `.flac` e imprime las métricas de cada transición. |
| `python -m src.main build-mix <salida.wav> --transition-bars 8` | Transiciones de 8 compases (`4`, `8`, `16` o `32`; por defecto `16`). |
| `python -m src.main build-mix <salida.wav> --quality-report calidad.json` | Guarda también las métricas en JSON. |
| `python -m src.main build-mix <salida.wav> --brain-decides` | Deja elegir a la red si `train-brain` la validó; si no, deciden las reglas. |
| `python -m src.main set-bpm "All About That Bass" 134` | Vuelve a analizar una pista partiendo de ese BPM (errores 3:2 o 2:1); conserva sus stems. |
| `python -m src.main set-key "Not Like Us" "B minor"` | Fija la tonalidad a mano (también en Camelot, `10A`); `--auto` la devuelve al análisis automático. |
| `python -m src.main refine-bpm` | Recalcula el BPM exacto de las pistas ya analizadas. |
| `python -m src.main upgrade-analysis` | Actualiza las pistas analizadas con una versión anterior del análisis (inicio de compás, frases y tonalidad automática) sin tocar BPM, rejilla, tonalidades manuales ni stems. `scan` también lo hace con las pistas de la carpeta. |
| `python -m src.main train-brain --pairs 40` | Mide pares reales, valida la red y la guarda en `data/dj_brain.pt` y `data/dj_brain.json`. |
| `python -m src.main export-rekordbox rekordbox.xml` | Exporta biblioteca y orden a Rekordbox XML. |
| `python -m src.main export-serato <carpeta>` | Copia las canciones en el orden de la sesión y etiqueta solo las copias. |
| `python -m src.main clean --dry-run` | Lista previsualizaciones y stems huérfanos; sin `--dry-run` los borra. |
| `python -m src.main gui` | Abre la interfaz gráfica. |
| `python -m pytest` | Ejecuta las 168 pruebas unitarias y de integración (también con `python -m unittest discover -s tests`). |
| `flake8 src tests scripts` | Comprueba el estilo PEP 8 (`max-line-length = 100`). |
| `python -m scripts.fetch_giantsteps` | Descarga GiantSteps+ en `data/giantsteps/` (CC BY-SA 4.0, ~600 MB, no se versiona). |
| `python -m scripts.evaluate_keys --giantsteps data/giantsteps` | Mide cada método de tonalidad; con `--csv ref.csv` (ruta, tonalidad) usa otra referencia. |
| `python -m scripts.measure_library data/medicion.json` | Mide las transiciones de la biblioteca; con `--compare antes.json` compara dos mediciones. |

---

## 🌐 Despliegue

Es una aplicación de escritorio, así que no se despliega en un servidor. Cada versión estable se publica desde `main` como etiqueta y release de GitHub (por ejemplo `v1.0.0`) con el código fuente; para usarla basta con seguir la sección Instalación y Configuración. No hay variables que definir en ninguna plataforma.

---

## 🎛️ Reglas DSP y Estrategias de Mezcla

### Nombres en la interfaz

La interfaz usa nombres sencillos; la CLI y el código, los internos.

| En la interfaz | Interno |
| :--- | :--- |
| Intercambio de bajos | `bass_swap` |
| Relevo por instrumentos | `stem_swap` |
| Salida a capela | `acapella_out` |
| Barrido de filtro | `filter_sweep` |
| Corte con redoble | `drum_roll_cut` |
| Corta / Media / Larga / Muy larga | `--transition-bars 4` / `8` / `16` / `32` |
| Gráfica Intel (rápido) | `--device openvino-gpu` |

### Catálogo de transiciones soportadas

| Estrategia | Condición de activación | Comportamiento por stems |
| :--- | :--- | :--- |
| `bass_swap` | Pistas compatibles en BPM (`±6%`) como mezcla principal. | Barrido paso-bajo en Track A, paso-alto progresivo en Track B durante toda la ventana e intercambio de `bass` en el golpe del compás N+1 (el 17 con 16 compases), sin solapar dos bajos. |
| `acapella_out` | Track A con voz dominante (`>= 34%`) y Track B con entrada más instrumental (`<= 28%`). | Mantiene la voz de A con eco sincronizado al BPM y *ducking* reactivo sobre melodía y voz de B. |
| `stem_swap` | Ambas pistas con alta carga vocal (`>= 32%`) sin repetirse consecutivamente. | Cruce `equal-power` en baterías/melodías, intercambio limpio de graves al centro y separación de voces. |
| `filter_sweep` | Subida marcada de energía hacia Track B (`rms_b > 1.12 * rms_a`). | Barrido paso-alto (`40 -> 1400 Hz`) sobre Track A mientras B entra sin graves hasta el golpe del *drop*. |
| `drum_roll_cut` | Salto de BPM superior al `±6%`. Se aplica siempre en ese caso, aunque se haya forzado otra estrategia, para no solapar pistas desfasadas. | Corta melodía, voz y bajo de A en el primer beat (con cola de eco), deja un loop de un compás de su batería durante 4 compases con redoble de corcheas en el último, y B entra de golpe. |

### Calidad de las transiciones (`src/quality.py`)

Cada transición se mide sobre el audio antes del limitador y frente a los cuerpos de A y B que la rodean. Si supera un umbral, se emite un aviso. Son las métricas v3 (`QUALITY_METRICS_VERSION`); las puntuaciones de versiones anteriores no son comparables.

| Métrica | Qué mide | Aviso si |
| :--- | :--- | :--- |
| `peak_dbfs` | Pico de la transición antes del limitador. | `> 0 dBFS` |
| `limited_ratio` | Fracción de tramas que pasan del techo del limitador (−1 dBFS) y tendrá que bajar. | `> 1%` |
| `edge_jump_db` | Salto de nivel en los bordes: último compás de A frente al primero del cruce, y último del cruce frente al primero de B. | `> 3 dB` |
| `level_dip_db` | Cuánto cae un compás del cruce bajo un crossfade ideal de potencia constante entre A y B solos en la misma ventana; aísla lo que resta el render (fades, filtros, ducking). | `> 3 dB` |
| `mean_level_diff_db` | Mayor diferencia de RMS entre el cruce entero y los cuerpos de A y B. Depende sobre todo del contenido (un break en la ventana la sube), así que es informativa. | nunca |
| `bass_excess_db` | Graves (`< 150 Hz`) de la transición frente a los cuerpos; un valor alto indica dos bajos a la vez. | `> 3 dB` |
| `beat_offset_ms` | Desfase entre los bombos de A y B en el solape (correlación de ataques por debajo de 150 Hz). | `> 20 ms` |

### DeepDJTransitionNet (`src/dj_brain.py`)

La red se entrena con transiciones reales: `train-brain` renderiza `bass_swap`, `stem_swap`, `acapella_out` y `filter_sweep` en pares de la biblioteca, puntúa cada render con las métricas de calidad y ajusta la cabeza de estrategia. Para validarla, cada par A → B se juzga con una red entrenada sin ningún par que contenga A o B, y se compara su elección con la de las reglas. Solo si la red gana en al menos 10 pares así se marca como validada en `data/dj_brain.json`, y solo entonces `--brain-decides` (o la casilla `Dejar que la IA elija el tipo de transición` de Ajustes) le deja elegir. Mientras tanto es asesora: su sugerencia aparece en el monitor y en el registro, pero no cambia el audio.

La red también predice el punto del bass swap, la profundidad del ducking y la intensidad del filtro. Esos parámetros vienen del preentrenamiento con reglas, así que `train-brain` renderiza cada par también con ellos. Solo se usan si suenan mejor que los valores por defecto en la estrategia que elige la red (`params_validated`), si la red decide y si no se forzó la estrategia. El informe guarda la huella SHA-256 de los pesos: si cambian, la red deja de contar como validada.

| Entrenamiento | Red | Reglas | Mejor elección posible | Resultado |
| :--- | :---: | :---: | :---: | :--- |
| 40 pares | 0,439 | 0,438 | 0,497 | Empate: no validada |
| 107 pares, con fase por bombos | 0,504 | 0,480 | 0,556 | Gana: validada |
| 107 pares, métricas v2, pares al azar | 0,476 | 0,456 | 0,513 | Gana: validada |
| 107 pares, métricas v2, sin las canciones de cada par | 0,450 | 0,456 | 0,513 | Pierde: no validada |

Puntuación media de `TransitionQuality.score` en pares no vistos (más alto es mejor). Las tres primeras filas repartían los pares al azar en 5 particiones, así que la red ya había oído las canciones del par por otros pares. Con la misma medición, al dejar fuera esas canciones la red pierde frente a las reglas: la ventaja anterior era memoria de las canciones, no criterio. Las métricas v2 son las del limitador con techo de −1 dBFS.

En esa misma medición, los parámetros de la red mejoran `bass_swap` (+0,064 de media en 107 pares) y casi no cambian `stem_swap` ni `acapella_out`. En las estrategias que elegiría la red ganan por solo 0,005 (88 pares), por debajo del margen de 0,01, así que tampoco se usan.

### Persistencia en SQLite (`src/db.py`)

| Tabla | Propósito |
| :--- | :--- |
| `tracks` | Metadatos musicales, `file_hash` único, `beat_grid_json`, `downbeat_grid_json`, `phrase_boundaries_json`, `camelot_code`, intervalos Intro/Outro y `analysis_version`. |
| `stems_cache` | Rutas a `vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`, modelo utilizado y caché `stem_gains_json` para restaurar el balance original. |

---

## 🗺️ Roadmap de Funcionalidades

- [x] Ingesta, BPM, rejilla de beats, frases y tonalidad Camelot (`src/analyzer.py`).
- [x] Separación por lotes con `htdemucs`, caché por hash y normalización conjunta (`src/separator.py`).
- [x] Orden óptimo por grafo Camelot, BPM *half/double-time* y curva de energía (`src/sequencer.py`).
- [x] Motor de mezcla en streaming con 5 estrategias, cues, rampa de tempo y limitador (`src/mixer.py`).
- [x] CLI y exportación `.wav`/`.flac` (`src/main.py`).
- [x] Reglas únicas para elegir transiciones en CLI y GUI.
- [x] Transiciones configurables (16 compases por defecto) y corte seco cuando el tempo no se puede cuadrar.
- [x] BPM exacto desde la rejilla de beats (`refine-bpm`) y corrección manual (`set-bpm`).
- [x] Inicio de compás estimado por bombo y armonía, también en las rejillas de Rekordbox y Serato (`upgrade-analysis`).
- [x] Métricas objetivas por transición e informe JSON.
- [x] Nivel estable dentro del cruce: fades de potencia constante, ducking relativo y compensación de hasta +3 dB (bajón medio de 3,6 a 0,7 dB en 30 pares).
- [x] Tonalidad con el perfil `edma` por tramos sobre la parte armónica, medida en GiantSteps+ (0,682 MIREX frente a 0,621), y corrección manual (`set-key`).
- [x] CI en GitHub Actions (flake8 y pytest).
- [x] Beatmatching medido sobre el audio y fase alineada por bombos (de 176 a 24 ms en el peor par medido).
- [x] `drum_roll_cut` con loop de batería de 4 compases y redoble.
- [x] `DeepDJTransitionNet` entrenada con transiciones reales; con la validación sin las canciones de cada par aún no gana a las reglas (0,450 frente a 0,456).
- [x] Separación acelerada en GPU Intel con OpenVINO.
- [x] Exportación a Rekordbox XML y a Serato en copias etiquetadas.
- [x] Interfaz guiada en cuatro pasos, pestaña de Ajustes, tutorial del primer inicio y renderizado nítido con escalado de pantalla.
- [ ] Detectar automáticamente los errores de BPM 3:2 y 2:1 durante el análisis.
- [ ] Comprobar de oído la alineación de compases del análisis v2.
- [ ] Repetir el entrenamiento de la red con otras bibliotecas y valoraciones de oído.
- [ ] Separación en la NPU Intel AI Boost (hoy compila, pero devuelve stems con ~34 % de error y no es más rápida que la CPU).
- [ ] Comprobar las copias exportadas abriéndolas en Serato DJ.
- [ ] Instalador o ejecutable para no depender de Python.

---

## 🤝 Contribuidores

| Contribuidor | Commits |
| :--- | :---: |
| Johan Rodríguez | 247 |

---

## 📚 Fuentes

<details>
<summary>Referencias técnicas usadas en el proyecto</summary>

* Rouard, Massa y Défossez, *Hybrid Transformers for Music Source Separation* (2022): el modelo `htdemucs`. [arXiv:2211.08553](https://arxiv.org/abs/2211.08553) y [facebookresearch/demucs](https://github.com/facebookresearch/demucs).
* McFee et al., *librosa: Audio and Music Signal Analysis in Python* (2015): beat tracking, onsets y cromagramas. [librosa.org](https://librosa.org/).
* Krumhansl y Kessler, perfiles tonales (1982), y el algoritmo de Krumhansl-Schmuckler para estimar la tonalidad.
* Perfiles `temperley` y `edma` tomados de [Essentia](https://essentia.upf.edu/) (`key.cpp`); `edma` es de Faraldo et al., *Key Estimation in Electronic Dance Music* (2016).
* [GiantSteps+ Key Dataset](https://zenodo.org/records/1095691) (CC BY-SA 4.0), usado solo para medir, sin redistribuirlo.
* Rueda de Camelot (Mixed In Key) para la compatibilidad armónica entre tonalidades.
* [Rubber Band Library](https://breakfastquay.com/rubberband/) a través de [Spotify Pedalboard](https://github.com/spotify/pedalboard) para el *time-stretch*.
* [serato-tags](https://github.com/Holzhaus/serato-tags): documentación del formato de las etiquetas `Serato Markers2` y `Serato BeatGrid` (la implementación de `src/serato.py` es propia).
* Formato de importación `rekordbox xml` de AlphaTheta (Pioneer DJ).
* [OpenVINO](https://docs.openvino.ai/) para ejecutar la red en la GPU Intel.

</details>

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia MIT; consulta el archivo [LICENSE](LICENSE).

---

## ✍️ Autor

Johan Rodríguez
