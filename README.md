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

# v0.2 - Metricas y sensibilidad de alpha

### Cambios principales
- Renombrado de variables de evaluacion: 'y_probs' (np.argmax(probs, axis=1)) y 'target_probs' (probs[filas, y]).
- Bloque de evaluacion separado tras el calculo de loss para registrar accuracy junto con el entrenamiento.
- alpha por defecto fijado en 0.01 como linea base conservadora.

### Experimentos (1500 epochs, lote fijo de 32)
- Base: 2.05 loss, 21.88% acc (apenas despega)
- alpha = 0.1: 0.0064 loss, 100.00% acc
- alpha = 0.5: 0.0007 loss, 100.00% acc
*Los valores de alpha se probaron en el mismo lote fijo para verificar el flujo, no para medir generalizacion.*

### Pendiente
- Reemplazar el divisor fijo 32 por el tamaño dinamico del lote.
- Probar evaluacion sobre datos separados.
- Migrar a un dataset real.