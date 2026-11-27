# ¿Favorece la prensa mexicana a algún partido?

Proyecto integrador de **Cálculo Diferencial e Integral III** (Universidad de Sonora). El proyecto analiza un conjunto de textos con herramientas de cálculo multivariable.

**Pregunta:** ¿los periódicos mexicanos describen a Morena y a la oposición con vocabulario distinto?

**Datos:** 30 notas reales publicadas entre 2022 y 2024 por 5 medios: El Universal, Milenio, El Financiero, Excélsior y Regeneración. Regeneración es el periódico de Morena y funciona como control positivo, es decir, una fuente cuyo sesgo se conoce de antemano. Cada medio cubre los mismos tres eventos: las gubernaturas de 2022, la selección de candidaturas de 2023 y los cierres de campaña de 2024. Para cada evento hay una nota centrada en Morena y otra en la oposición. Cada nota se representa como un vector en ℝ¹² con las frecuencias de 12 términos de encuadre.

El diseño, los términos, las reglas de conteo y las limitaciones están en [data/README.md](data/README.md).

## Estructura
```
data/manifest.csv              URLs de las 30 notas (medio, evento, enfoque)
data/datos_proyecto.csv        vectores de frecuencias de los 12 términos (Bloques I–II)
data/caracteristicas_texto.csv palabras, oraciones y palabras distintas (Bloque III)
data/metadatos.csv             fecha, evento y enfoque de cada nota
scripts/                       descarga, extracción, limpieza y construcción del dataset
notebooks/                     ocho bloques y una extensión opcional de ciencia de datos
notebooks/src/                 código fuente de los notebooks
figuras/                       gráficas generadas por los notebooks
resultados/                    resultados numéricos en formato JSON
```

## Ejecutar los notebooks

Desde la raíz del repositorio, instala las dependencias e inicia Jupyter en `notebooks/`:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd notebooks
../.venv/bin/jupyter lab
```

Abre los notebooks de `Bloque-I.ipynb` a `Bloque-VIII.ipynb` o `Extra-Ciencia-de-Datos.ipynb` y ejecuta todas las celdas. Los notebooks usan los CSV incluidos en `data/`.

## Reconstruir los datos
Los textos de las notas pertenecen a cada medio, por eso no se incluyen en este repositorio. Para reconstruirlos:
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
bash scripts/fetch.sh
.venv/bin/python -I scripts/extract.py data
.venv/bin/python -I scripts/clean.py data
.venv/bin/python -I scripts/build_dataset.py data
```
Las páginas pueden cambiar con el tiempo, así que una descarga futura podría dar conteos ligeramente distintos. Los CSV de `data/` son los que usa el análisis.
