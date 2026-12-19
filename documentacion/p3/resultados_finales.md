# Resultados finales — P3 v3.0.0

Ejecución oficial del 2026-12-19 sobre el commit de congelamiento `ca134eb`. Partición: **prueba reservada** (885 registros, 284 abandonos, prevalencia 0.3209). Todas las cifras salen de `resultados/p3/`. Esta sección solo informa lo observado; la interpretación está en `discusion.md`.

## 1. Contraste primario (semilla 17)

| Indicador | Valor |
|---|---|
| AP Lineal | 0.5415 |
| AP MLP16 | 0.5321 |
| Δ = AP<sub>MLP16</sub> − AP<sub>Lineal</sub> | **−0.0094** |
| IC bootstrap pareado 95 % (2000, semilla 2027) | **[−0.0401, 0.0203]** |
| Proporción de remuestreos con Δ* ≤ 0 | 0.7415 |
| Criterio favorable (Δ ≥ 0.02 y límite inferior > 0) | **No se cumple** |
| Clasificación de la hipótesis | **Inconclusa** |

El límite superior (0.0203) es mayor que 0, así que la clasificación no es «refutada». Fuente: `resultados/p3/contraste_hipotesis.csv`.

### Contrastes exploratorios (semilla 17)

| Contraste | Δ | IC 95 % |
|---|---|---|
| RBF16 − Lineal | −0.0642 | [−0.1070, −0.0183] |
| RBF16 − MLP16 | −0.0548 | [−0.1026, −0.0069] |

## 2. Métricas en la prueba (media ± DE de 5 semillas)

| Métrica | Lineal | MLP16 | RBF16 |
|---|---|---|---|
| **AP** | **0.5417 ± 0.0003** | 0.5269 ± 0.0064 | 0.4652 ± 0.0084 |
| AUC-ROC | 0.7257 ± 0.0002 | 0.7068 ± 0.0055 | 0.6546 ± 0.0053 |
| Exactitud | 0.7130 ± 0.0011 | 0.7049 ± 0.0072 | 0.6834 ± 0.0063 |
| Precisión | 0.5880 ± 0.0032 | 0.5633 ± 0.0202 | 0.5240 ± 0.0324 |
| Sensibilidad | 0.3528 ± 0.0016 | 0.3606 ± 0.0230 | 0.1394 ± 0.0225 |
| F1 | 0.4410 ± 0.0018 | 0.4392 ± 0.0173 | 0.2198 ± 0.0296 |
| Entrenamiento (s) | 0.90 ± 0.01 | 1.46 ± 0.03 | 0.95 ± 0.01 |
| Inferencia de 885 registros (ms) | 4.6 ± 0.1 | 4.8 ± 0.3 | 3.9 ± 0.0 |
| Parámetros | 55 | 897 | 17 + 864 coordenadas |

## 3. AP por semilla

| Semilla | Lineal | MLP16 | RBF16 | Δ MLP16 − Lineal | Mayor AP |
|---|---|---|---|---|---|
| 17 | 0.5415 | 0.5321 | 0.4773 | −0.0094 | Lineal |
| 23 | 0.5420 | 0.5199 | 0.4551 | −0.0221 | Lineal |
| 41 | 0.5414 | 0.5341 | 0.4691 | −0.0073 | Lineal |
| 59 | 0.5415 | 0.5210 | 0.4609 | −0.0205 | Lineal |
| 71 | 0.5418 | 0.5273 | 0.4634 | −0.0145 | Lineal |

Δ medio MLP16 − Lineal: −0.0148 ± 0.0065. MLP16 no supera a Lineal en ninguna semilla.

## 4. Matrices de confusión, semilla 17 (umbral 0.5)

| Modelo | VN | FP | FN | VP |
|---|---|---|---|---|
| Lineal | 531 | 70 | 183 | 101 |
| MLP16 | 524 | 77 | 180 | 104 |
| RBF16 | 562 | 39 | 233 | 51 |

Las 15 matrices están en `resultados/p3/matrices_confusion.csv`.

## 5. Entrenamiento, validación y prueba (AP media)

| Modelo | Entrenamiento | Validación | Prueba | Prueba − validación |
|---|---|---|---|---|
| Lineal | 0.5918 | 0.5593 | 0.5417 | −0.0176 |
| MLP16 | 0.7003 | 0.5285 | 0.5269 | −0.0016 |
| RBF16 | 0.4815 | 0.4379 | 0.4652 | +0.0273 |

El orden de las tres arquitecturas es el mismo en validación y en prueba.

## 6. Robustez (AP media en la prueba, descriptiva)

| Análisis | Nivel | Lineal | MLP16 | RBF16 |
|---|---|---|---|---|
| Sin perturbar | — | 0.5417 | 0.5269 | 0.4652 |
| Ruido numérico | 0.10 DE | 0.5417 | 0.5272 | 0.4650 |
| Ruido numérico | 0.50 DE | 0.5382 | 0.5169 | 0.4561 |
| Perturbación categórica | 10 % | 0.5193 | 0.5040 | 0.4605 |
| Perturbación categórica | 20 % | 0.4997 | 0.4886 | 0.4479 |
| Entrenamiento al 50 % | — | 0.5391 | 0.5209 | 0.4420 |
| Entrenamiento al 75 % | — | 0.5462 | 0.5248 | 0.4536 |
| Máximo 600 épocas | — | 0.5415 (converge en 365–414 épocas) | 0.5088 (600 épocas, sin converger) | 0.4807 (600 épocas) |

Lineal mantiene la AP más alta en todas las condiciones. Detalle por repetición y semilla: `resultados/p3/sensibilidad.csv`.

## 7. Errores (semilla 17)

* Falsos negativos: Lineal 183, MLP16 180, RBF16 233 de 284 abandonos.
* Falsos positivos por clase original: Lineal 37 Graduate y 33 Enrolled; MLP16 42 y 35; RBF16 27 y 12. Enrolled es el 26 % de la clase negativa de la prueba (159 de 601), pero aporta casi la mitad de los falsos positivos de Lineal y MLP16. Con Lineal, el 21 % de los Enrolled (33 de 159) recibe una alerta, frente al 8 % de los Graduate (37 de 442).
* 170 de los 885 registros se clasifican mal con los tres modelos; 524 se clasifican bien con los tres.

## 8. Reproducibilidad

Una reproducción en un clon y entorno virtual nuevos y la ejecución completa del notebook dieron diferencia 0.0 en métricas, puntuaciones, contraste bootstrap y sensibilidad. Solo cambian los tiempos. Ver `informe_reproducibilidad.md`.
