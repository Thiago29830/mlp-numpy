# MLP desde cero con NumPy (v0.1)

Esta es la primera version de mi MLP. Un prototipo de 2 capas (64-64-10)

Actualmente es un prototipo funcional entrenado sobre datos sinteticos aleatorios (el loss baja de forma sostenida, aunque de manera lenta).

## Limitaciones actuales
- Sin mini-batches.
- Sin train/val split.
- Sin metrica de accuracy.
- Convergencia lenta por hiperparametros conservadores (como el alpha).

## Proximos pasos (v0.2 / v0.3)
- Probar valores de alpha mas altos.
- Agregar medicion de accuracy.
- Migrar a un dataset real.