# Selección multicriterio de configuraciones de aprendizaje automático para detectar fraude en compras no presenciales con tarjeta bajo capacidad limitada de revisión

🇬🇧 [English version](README.md)

Código, protocolo y documentos del proyecto de tesis de maestría:

> G. J. Ignacio Villacorta, **"Framework multicriterio para detectar fraude en compras no presenciales con tarjeta mediante aprendizaje automático bajo capacidad limitada de alertas"**, Maestría en Inteligencia Artificial, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú, 2026.

## Estado

| Componente | Estado |
|---|---|
| Problema, objetivos e hipótesis (Cap. I) | ✅ Hecho |
| Marco teórico y revisión PRISMA 2020 de 23 estudios (Cap. II) | ✅ Hecho |
| Metodología y protocolo fijado de antemano (Cap. III) | ✅ Hecho |
| Código del framework (datos, 168 configuraciones, MODM, MCDM, estadística) | ✅ Implementado y probado con datos sintéticos |
| Experimentos en IEEE-CIS y ULB | ⏳ **Pendientes: aún no hay resultados** |

> ⚠️ Este repositorio **todavía no reporta resultados de la tesis**. Lo que imprime `examples/demo_synthetic.py` sale de datos simulados y solo muestra que el flujo funciona de punta a punta.

## Resumen

Los equipos de prevención de fraude solo pueden revisar una pequeña parte de las alertas, pero los modelos suelen evaluarse con métricas globales y elegirse con una sola métrica. El framework propone:

- tratar como alternativa la **configuración** (algoritmo × tratamiento del desbalance × hiperparámetros), no el algoritmo: **168 configuraciones** por conjunto de datos;
- medir la detección con **recall@k**, con una capacidad de revisión de **k = 1 %** (0,5 %, 2 % y 5 % como sensibilidad);
- conservar la **frontera de Pareto** (MODM) según recall@1 %, FPR@R50 y latencia ≤ 100 ms;
- ordenarla con **AHP-TOPSIS** (MCDM), incorporando la **estabilidad de las explicaciones SHAP**;
- distinguir la configuración **óptima** de la **robusta** con un análisis de sensibilidad de los pesos.

La revisión sistemática (205 registros → 23 estudios) mostró que ningún estudio combina la capacidad limitada de revisión con una selección multicriterio formal, y que ninguno usa AHP ni TOPSIS.

## Protocolo

- **Datos:** IEEE-CIS decide las hipótesis; ULB sirve de contraste. No se redistribuyen (ver [`data/README.md`](data/README.md)).
- **Partición:** cronológica 60/20/20; la prueba se usa una sola vez; 5 semillas (11, 22, 33, 44 y 55).
- **Estadística:** 10 ventanas temporales en IEEE-CIS, Wilcoxon con Holm, Friedman y W de Kendall; bootstrap por bloques en ULB.
- **Umbrales U1–U10:** ver la tabla del [README en inglés](README.md#evaluation-protocol) o el Capítulo III de la tesis.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
pytest -q
python scripts/01_prepare_data.py --dataset ieee_cis
python scripts/02_generate.py   --dataset ieee_cis
python scripts/03_select.py     --dataset ieee_cis
python scripts/04_test.py       --dataset ieee_cis     # una sola vez
python examples/demo_synthetic.py                       # demo con datos simulados
```

## Documentos

| Documento | Archivo |
|---|---|
| Avance de tesis, Caps. I–III | [docs/tesis/Avance_tesis_v6.pdf](docs/tesis/Avance_tesis_v6.pdf) |
| Laboratorios 2, 3, 4, 6 y 11 | [docs/laboratorios/IGNACIO_GERARDO_Laboratorios_2_3_4_6_11_v1.pdf](docs/laboratorios/IGNACIO_GERARDO_Laboratorios_2_3_4_6_11_v1.pdf) |
| Paper en español | [docs/paper/IGNACIO_GERARDO_Paper_Español_v1.pdf](docs/paper/IGNACIO_GERARDO_Paper_Español_v1.pdf) |
| Paper en inglés | [docs/paper/IGNACIO_GERARDO_Paper_Ingles_v1.pdf](docs/paper/IGNACIO_GERARDO_Paper_Ingles_v1.pdf) |

## Uso de IA generativa

Un asistente de inteligencia artificial (Claude, de Anthropic) apoyó la búsqueda y el cribado de la literatura, la redacción y traducción de los documentos y la programación de este repositorio. El autor revisó el contenido y asume la responsabilidad por él.

## Licencia

Código: MIT. Documentos en `docs/`: CC BY 4.0. Los conjuntos de datos se rigen por sus licencias originales en Kaggle.
