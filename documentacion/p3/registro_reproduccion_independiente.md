# Registro de reproducción independiente — P3 v3.0.0

**Estado: no realizada.** Este archivo es la plantilla y el procedimiento para que un integrante distinto del autor principal reproduzca P3. Las ejecuciones automáticas (`informe_reproducibilidad.md`) no la sustituyen. No completar este registro con datos que no correspondan a una ejecución real.

## 1. Procedimiento

1. Use una computadora o una cuenta de Colab propia, distinta de la del autor principal.
2. Obtenga `data.csv` de la fuente oficial: https://archive.ics.uci.edu/static/public/697/data.csv (o el ZIP de la página de UCI 697). No use la copia del autor principal.
3. **Local (Linux, macOS o Windows con Python 3.13):**
   ```bash
   git clone -b p3 https://github.com/yayoscar/neural-research-challenge.git
   cd neural-research-challenge
   cp RUTA/data.csv data/data.csv
   bash scripts/ejecutar_p3.sh            # en Windows: siga los comandos del README, sección «Ejecución local»
   ```
   **Colab:** abra `notebooks/P3_validacion_final_v3.0.ipynb`, ejecute la celda 1, reinicie la sesión si lo pide, suba `data.csv` a `/content/neural-research-challenge/data/` y ejecute todo.
4. Anote los valores de la tabla siguiente desde `resultados/p3/nueva_ejecucion/` (local) o desde la salida del notebook.
5. Guarde `comparacion_con_referencia.json` y la versión de Python y bibliotecas.
6. Si algo difiere, no modifique la evidencia: anote la diferencia y su posible causa.

## 2. Valores de referencia (R0)

| Elemento | Valor esperado |
|---|---|
| SHA-256 normalizado del CSV | `4b15c8e0b1fc9ea1e7994caaff47db72c07e0049bf9e47758aa53c2fc7fd6376` |
| AP Lineal semilla 17 (prueba) | 0.5415 |
| AP MLP16 semilla 17 (prueba) | 0.5321 |
| Δ y IC 95 % | −0.0094 [−0.0401, 0.0203] |
| Clasificación | inconclusa |
| AP media Lineal / MLP16 / RBF16 | 0.5417 / 0.5269 / 0.4652 |

## 3. Registro (llenar por el integrante)

| Campo | Valor |
|---|---|
| Integrante | |
| Fecha y hora | |
| Entorno (Colab o local; sistema operativo; procesador) | |
| Versión de Python y bibliotecas | |
| Commit de `p3` usado | |
| Hash del CSV obtenido | |
| ¿Coincide el hash? | |
| AP Lineal / MLP16 semilla 17 | |
| Δ e IC 95 % | |
| Clasificación | |
| Máx. diferencia de métricas con R0 | |
| Predicciones distintas | |
| ¿Pasan las pruebas (`pytest`)? | |
| Observaciones y discrepancias | |
| Firma o confirmación del integrante | |

## 4. Criterio de aceptación sugerido

Reproducción aceptada si el hash coincide, la clasificación es la misma y las métricas difieren menos de 1e-6. Diferencias mayores no invalidan el estudio, pero deben explicarse (versión de bibliotecas, procesador) antes de la defensa.
