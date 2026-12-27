# Roadmap

Pendientes del proyecto, ordenados por impacto en el sonido. Cada punto dice por qué hace falta y cómo se comprueba que quedó resuelto.

## 1. Beatmatching corregido con el audio

**Por qué.** Desde que el BPM se calcula sobre la rejilla de beats (`refine_bpm_from_beats`), el error de tempo bajó de ~2 % a ~0,1-0,4 %, pero en una transición de 16 compases ese resto todavía se nota. Medido con `quality.py` sobre la biblioteca local (diciembre de 2026):

| Par | 4 compases | 16 compases |
| :--- | :---: | :---: |
| `Bad Bunny - EoO` → `The Living Tombstone - Five Nights at Freddy's` | 15 ms | 58 ms (deriva de ~10 ms por compás) |
| `The Living Tombstone - Five Nights at Freddy's` → `LA OBSESIÓN - Mameleee` | 3 ms | 26 ms |
| `Jay Wheeler - Fuga` → `Bad Bunny - EoO` | 242 ms | 254 ms (desfase de fase constante) |

**Qué hacer.** Dentro de la ventana de cruce, medir con la correlación de bombos de `quality.py` el desfase al principio y al final, corregir el `stretch_rate` con la deriva y desplazar la entrada de B con la fase. Buscar con remuestreo lineal (barato, con la misma temporización) y aplicar Rubber Band solo al resultado final. Quedarse con la corrección únicamente si mejora el desfase medido.

**Hecho cuando.** `beat_offset_ms` queda por debajo de 20 ms en las transiciones de 16 compases de la biblioteca de prueba.

## 2. `drum_roll_cut` con loop de batería

**Por qué.** La guía original (`MASTER_PROMPT.md`) pide cortar melodía y bajo de A, dejar un loop de 4 compases de `drums` y lanzar el estribillo de B. Hoy es un echo-out de 2 compases.

**Hecho cuando.** La estrategia deja sonar 4 compases de batería de A en loop antes del golpe de B, sin clics en los empalmes del loop.

## 3. Entrenar `DeepDJTransitionNet` con datos reales

**Por qué.** La red se entrena con ejemplos sintéticos etiquetados por las mismas reglas que eligen las transiciones, así que solo puede imitarlas y por eso es asesora.

**Qué hacer.** Renderizar varias estrategias por par de canciones de la biblioteca, puntuarlas con `quality.py` (y, si se quiere, con valoraciones propias) y entrenar con esa puntuación como objetivo.

**Hecho cuando.** En pares que no ha visto, la estrategia que elige la red obtiene de media menos avisos de calidad que la que eligen las reglas. Solo entonces tiene sentido dejar que decida.

## 4. Otros

- Exportación de cues en formato Rekordbox/Serato XML.
- Capturas de pantalla en `docs/capturas/`.
