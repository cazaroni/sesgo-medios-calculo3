# Corpus: cobertura de Morena vs. oposición en 5 medios (2022–2024)

## Diseño (Opción B)
5 medios × 6 notas = 30 documentos. En cada medio hay 3 eventos emparejados, con una nota centrada en Morena y otra en la oposición:

| Evento | Morena | Oposición |
|---|---|---|
| E1-2022: gubernaturas del 5 de junio de 2022 | triunfos de Morena (Hgo., Oax., QRoo, Tamps.) | triunfos del PAN-PRI-PRD (Ags., Dgo.) |
| E2-2023: selección de candidaturas (sep–dic 2023) | Sheinbaum, coordinadora de la 4T | Xóchitl Gálvez, Frente Amplio por México |
| E3-2024: cierre de la campaña presidencial (mayo 2024) | cierre de Sheinbaum | cierre de Gálvez |

Los 12 términos son solo palabras de **encuadre** (framing), no nombres de partidos. Así, comparar notas sobre Morena con notas sobre la oposición *dentro de un mismo medio* muestra si el medio describe a cada lado con un vocabulario distinto.

| Medio | Posición percibida (se pone a prueba, no se da por hecha) |
|---|---|
| El Universal | diario nacional de referencia, centro |
| Milenio | centro |
| El Financiero | negocios, crítico del gobierno |
| Excélsior | tradicional, centro-derecha / institucional |
| Regeneración | **periódico oficial de Morena**: es medio partidista, no independiente. Se incluye como *control positivo*, es decir, una fuente cuyo sesgo se conoce de antemano. Si el método no lo detecta, el método no sirve. |

Medios descartados por razones técnicas: La Jornada (protección anti-bots de Cloudflare), Reforma (muro de pago), Proceso (devuelve 403 en las notas), Animal Político (las notas se cargan solo con JavaScript), SinEmbargo (403). No se intentó evadir ninguna de estas restricciones.

## Flujo de procesamiento
```
data/manifest.csv            30 URLs con medio / evento / enfoque
  → curl                     data/raw/<Dn>/page.html
  → scripts/extract.py       data/texts/<Dn>.txt     (trafilatura; titular + cuerpo)
  → scripts/clean.py         data/clean/<Dn>.txt     (quita "Lee también", promociones, [Publicidad], iniciales de autor)
  → scripts/build_dataset.py data/datos_proyecto.csv, metadatos.csv, caracteristicas_texto.csv
```
Se ejecuta con: `.venv/bin/python -I scripts/<script>.py data`

## Términos (familias de palabras, sin distinguir acentos)
triunfo (triunfo, victoria, ganó/ganar/ganador…), historia, pueblo, transformación (incluye 4T), unidad, esperanza, democracia, ciudadanos, mentira (incluye calumnia), inseguridad (incluye violencia, crimen, delincuencia), corrupción (incluye fraude), privatización.

Reglas de contexto (excluyen nombres propios y sentidos literales):
- historia: no cuenta en los nombres de coalición "Sigamos Haciendo Historia" / "Juntos Haremos Historia".
- transformación: no cuenta en el cargo oficial "Comités de Defensa de la Cuarta Transformación".
- ciudadanos: no cuenta en "Movimiento Ciudadano" ni en "Atención Ciudadana".
- pueblo: solo cuenta "el/al/del/nuestro pueblo". No cuentan "su pueblo natal", "fiesta de pueblo" ni "pueblos indígenas".
- unidad: no cuenta en "Unidad Técnica de Fiscalización" (INE).

Los términos se eligieron por frecuencia en todo el corpus y porque cada documento debe tener al menos un término (un vector cero no puede normalizarse en el Bloque 1). **No** se eligieron por si separan a Morena de la oposición. Se hicieron dos ajustes, y deben mencionarse en el reporte:
1. "triunfo" se amplió a las formas de *ganar*.
2. "acusación" (casi siempre un verbo neutral de reporteo) se sustituyó por "privatización", porque D28 no tenía ningún término. Las 5 apariciones de "privatización" están en D28.

## Características del Bloque III (reales, no simuladas)
- Palabras: tokens de letras, sin números.
- Oraciones: fragmentos que terminan en . ! ? … o en un salto de línea (titulares y viñetas no llevan punto final).
- Palabras distintas: formas únicas en minúsculas.
- Términos especializados: suma de los 12 conteos.

## Limitaciones
- Con 30 notas, los resultados son sugerentes, no concluyentes.
- Muchas notas citan discursos de los candidatos, así que parte del vocabulario es de las campañas y no del medio. Por eso la evidencia de sesgo está en comparar *medios* sobre el mismo evento, no en el contraste Morena/oposición en bruto.
- D4 (13 nov 2023) y D27 (10 dic 2023) caen fuera de septiembre, pero dentro del periodo de selección de candidaturas.
- D1, D12, D20 y D29 tienen solo una aparición de algún término, así que su vector normalizado es un vector de la base canónica.
