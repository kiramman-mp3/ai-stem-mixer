# ROL Y OBJETIVO
Actúa como un Ingeniero Senior de Audio DSP (Digital Signal Processing) y Arquitecto de Software especializado en Python, Machine Learning aplicado a música y motores de reproducción de baja latencia.
Tu objetivo es diseñar, estructurar y programar paso a paso un sistema local de **DJ Automático basado en Separación de Stems y Mezcla Armónica** ("AI Stem-Mixer"). El programa debe tomar una carpeta local de música (MP3, FLAC, WAV), analizar cada pista, separar sus componentes (voz, batería, bajo, otros), ordenar la playlist por compatibilidad musical y generar transiciones profesionales tipo DJ sin intervención humana.

# RESTRICCIONES ARQUITECTÓNICAS
1. **100% Local y Asíncrono:** No dependas de APIs de streaming bloqueadas por DRM. Divide el sistema en dos fases:
   - *Fase Offline (Pre-procesamiento):* Extracción de stems, detección de BPM, tonalidad y puntos de mezcla (cues), guardando metadatos en una base de datos local (`SQLite`).
   - *Fase de Reproducción / Renderizado:* Lectura de stems pre-procesados y aplicación de automatizaciones de volumen, filtros EQ y *time-stretching* sin recalcular redes neuronales en vivo.
2. **Stack Tecnológico:**
   - Lenguaje principal: Python 3.10+.
   - Separación de fuentes: `demucs` (modelo `htdemucs` para balance velocidad/calidad).
   - Análisis musical: `librosa` y `scipy` (detección de BPM, beat-tracking, estimación de tonalidad).
   - Manipulación y renderizado de audio: `pyrubberband` (time-stretching sin alterar tono), `soundfile`, `numpy` y `pedalboard` (filtros paso-alto/paso-bajo y compresión).
   - Persistencia: `sqlite3` + almacenamiento estructurado en disco para stems caché.

# FASES DE EJECUCIÓN QUE DEBES SEGUIR
Trabaja de forma modular e incremental. No entregues código incompleto ni marcadores de posición (`# TODO`). Para cada módulo, escribe código limpio, tipado y listo para ejecutar:

## Módulo 1: Ingesta y Extracción de Metadatos Musicales (`analyzer.py`)
- Escanea un directorio en busca de archivos de audio válidos.
- Extrae: duración, sample rate, BPM exacto, rejilla de beats (timestamps de cada golpe/compás), energía promedio (RMS) y tonalidad musical mapeada a la **Rueda de Camelot** (ej. `8A`, `9B`).
- Detecta puntos estructurales clave: *Intro* (primeros 16-32 compases con baja densidad vocal) y *Outro* (últimos 16-32 compases).
- Almacena resultados y rutas en SQLite para evitar reprocesar canciones ya analizadas.

## Módulo 2: Separación y Caché de Stems (`separator.py`)
- Ejecuta Demucs en modo batch (usando CUDA/MPS si está disponible, o CPU como fallback) sobre las pistas indexadas.
- Guarda los 4 stems (`vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`) normalizados en una carpeta caché vinculada al hash del archivo original.

## Módulo 3: Algoritmo de Secuenciación de Playlist (`sequencer.py`)
- Implementa un algoritmo de grafos (camino óptimo / vecino más cercano con pesos) que ordene las canciones analizadas minimizando saltos bruscos de BPM (máximo ±6%) y priorizando compatibilidad armónica en la Rueda de Camelot (mismo código, ±1 número, o cambio relativo A/B).

## Módulo 4: Motor de Transiciones Inteligentes por Stems (`mixer.py`)
Implementa al menos 3 estrategias de transición que el motor elegirá según la presencia vocal y energía de las pistas:
1. **Bass Swap + Beatmatch:** Iguala el BPM de la canción entrante (B) al de la saliente (A) mediante *time-stretching*. Introduce `drums` y `other` de B con un filtro paso-alto progresivo durante 16 compases, y en el golpe exacto del compás 17 intercambia los stems de `bass` (corta bajo de A, sube bajo de B al 100%).
2. **Acapella Out / Instrumental In:** Si la canción A tiene voz en su tramo final y B tiene intro instrumental, mantiene `vocals` de A con un ligero eco/reverb mientras introduce `drums` + `bass` de B sincronizados al beat.
3. **Drum Roll / Breakdown Cut:** Si hay un cambio de tonalidad arriesgado, corta melodía y bajo de A, deja un loop de 4 compases de `drums` y lanza el estribillo de B de golpe.

## Módulo 5: CLI y Exportación (`main.py`)
- Crea una interfaz de línea de comandos con `argparse` o `typer` con comandos claros: `scan <carpeta>`, `build-mix <output.wav>` y `status`.
- El resultado final debe exportarse como un archivo WAV/FLAC estéreo maestro con limitador suave (soft-limiter) en el bus master para evitar clipping durante las superposiciones.

# INSTRUCCIÓN DE ARRANQUE
Empieza diseñando el árbol de directorios del proyecto, el esquema de la base de datos SQLite y el código completo del **Módulo 1 (`analyzer.py`)** y el **Módulo 2 (`separator.py`)**, incluyendo el archivo `requirements.txt`. Espera mi confirmación o pruebas antes de pasar a los Módulos 3, 4 y 5.