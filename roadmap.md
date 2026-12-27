# Roadmap

Pendientes del proyecto, ordenados por impacto en el sonido. Cada punto dice por qué hace falta, cómo se comprueba que quedó resuelto y, si ya se hizo, qué se midió.

## 1. Beatmatching corregido con el audio — hecho

**Por qué.** Desde que el BPM se calcula sobre la rejilla de beats (`refine_bpm_from_beats`), el error de tempo bajó de ~2 % a ~0,1-0,4 %, pero en una transición de 16 compases ese resto todavía se nota. Medido con `quality.py` sobre la biblioteca local (diciembre de 2026):

| Par | 4 compases | 16 compases |
| :--- | :---: | :---: |
| `Bad Bunny - EoO` → `The Living Tombstone - Five Nights at Freddy's` | 15 ms | 58 ms (deriva de ~10 ms por compás) |
| `The Living Tombstone - Five Nights at Freddy's` → `LA OBSESIÓN - Mameleee` | 3 ms | 26 ms |
| `Jay Wheeler - Fuga` → `Bad Bunny - EoO` | 242 ms | 254 ms (desfase de fase constante) |

**Qué hacer.** Dentro de la ventana de cruce, medir con la correlación de bombos de `quality.py` el desfase al principio y al final, corregir el `stretch_rate` con la deriva y desplazar la entrada de B con la fase. Buscar con remuestreo lineal (barato, con la misma temporización) y aplicar Rubber Band solo al resultado final. Quedarse con la corrección únicamente si mejora el desfase medido.

**Hecho cuando.** `beat_offset_ms` queda por debajo de 20 ms en las transiciones de 16 compases de la biblioteca de prueba.

**Resultado.** `refine_beatmatch` (`src/cues.py`) busca a la vez el factor de tempo (±0,8 %, pasos de 0,05 %) y la fase (±medio beat). Al medir apareció una segunda causa: el motor R3 de Rubber Band (`high_quality=True`) adelanta los beats un ~0,16 %; con R2 la temporización es exacta y el render es ~2,5 veces más rápido. Los tres pares de la tabla quedan en 2, 1 y 3 ms a 16 compases.

**Queda.** En algunos pares con ritmos muy distintos (por ejemplo `Trueno - PUMAS` → `Bad Bunny - BOKeTE`) la correlación de ataques encuentra un máximo a ~176 ms y no lo corrige. Hace falta un criterio de fase basado en los downbeats además de los ataques.

## 2. `drum_roll_cut` con loop de batería — hecho

**Por qué.** La guía original (`MASTER_PROMPT.md`) pide cortar melodía y bajo de A, dejar un loop de 4 compases de `drums` y lanzar el estribillo de B. Hoy es un echo-out de 2 compases.

**Hecho cuando.** La estrategia deja sonar 4 compases de batería de A en loop antes del golpe de B, sin clics en los empalmes del loop.

**Resultado.** `build_drum_loop` (`src/transitions.py`) repite el primer compás de la batería de A y cierra con un redoble (dos negras y cuatro corcheas), con fundidos de 128 muestras en cada empalme. Melodía, voz y bajo de A se cortan en el primer beat con una cola de eco. Dos renders reales sin avisos de calidad.

## 3. Entrenar `DeepDJTransitionNet` con datos reales — hecho, sin validar

**Por qué.** La red se entrena con ejemplos sintéticos etiquetados por las mismas reglas que eligen las transiciones, así que solo puede imitarlas y por eso es asesora.

**Qué hacer.** Renderizar varias estrategias por par de canciones de la biblioteca, puntuarlas con `quality.py` (y, si se quiere, con valoraciones propias) y entrenar con esa puntuación como objetivo.

**Hecho cuando.** En pares que no ha visto, la estrategia que elige la red obtiene de media menos avisos de calidad que la que eligen las reglas. Solo entonces tiene sentido dejar que decida.

**Resultado.** `train-brain` (`src/brain_training.py`) renderiza las cuatro estrategias largas en cada par, las puntúa con `TransitionQuality.score` y ajusta la cabeza de estrategia de la red. Con 40 pares de la biblioteca y validación cruzada de 5 particiones, la red obtiene 0,439 de puntuación media, las reglas 0,438 y el máximo posible (elegir siempre la mejor) 0,497. La red no gana con margen, así que queda marcada como no validada y `--brain-decides` sigue dejando decidir a las reglas.

**Queda.** Hay margen (0,06 entre reglas y máximo), pero 40 pares no bastan para aprenderlo. Siguientes pasos: más pares (`--pairs 120`), valoraciones propias además de las métricas, y arreglar antes los pares con desfase de fase del punto 1, que puntúan casi 0 con cualquier estrategia y solo añaden ruido.

## 4. Otros

- Exportación a Rekordbox XML — hecho (`export-rekordbox`): BPM, rejilla, tonalidad, cuatro Hot Cues y la playlist ordenada.
- Exportación a Serato — pendiente. Serato no importa XML: guarda cues y rejillas en etiquetas binarias (`GEOB`) dentro de cada archivo de audio, así que exige reescribir los archivos de la biblioteca. Se deja fuera hasta que se decida asumir ese riesgo.
- Capturas de pantalla en `docs/capturas/` — hecho, con una biblioteca sintética.
