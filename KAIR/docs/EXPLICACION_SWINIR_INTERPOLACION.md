# Explicación Completa del Modelo SwinIR para Interpolación de Rebanada Intermedia

## 1. ¿Qué tarea está resolviendo este modelo en este repositorio?

En este proyecto, SwinIR no se usa para super-resolución clásica (x2, x4, etc.), sino para **interpolación de rebanada intermedia** en imágenes histológicas.

La tarea es:

- Entrada: dos cortes reales de la pila 3D, uno superior (`top`) y uno inferior (`bottom`).
- Salida: el corte intermedio estimado (`mid`) entre ambos.

Formalmente:

\[
\hat{I}_{mid} = f_\theta(I_{top}, I_{bottom})
\]

Y durante entrenamiento se compara contra el corte intermedio real con pérdida L2 (MSE):

\[
\mathcal{L}(\theta) = \|\hat{I}_{mid} - I_{mid}\|_2^2
\]

## 2. ¿Dónde se configura esta tarea?

En la configuración de entrenamiento:

- Archivo: [options/swinir/train_swinir_finetune.json](options/swinir/train_swinir_finetune.json)
- Señales clave:
  - `"task": "swinir_slice_interpolation_nanfix"`
  - `"model": "plain2"` (modelo de entrenamiento para dos entradas)
  - `"dataset_type": "swinir_interpolation"`
  - `"net_type": "swinir"`
  - `"in_chans": 6`
  - `"out_chans": 3`
  - `"interpolation": true`
  - `"upscale": 1`

Esto ya te indica que:

- El modelo toma 6 canales de entrada (top RGB + bottom RGB).
- Predice 3 canales (la rebanada intermedia RGB).
- No hay cambio de resolución espacial (no hace upsampling), porque `upscale=1`.

## 3. Pipeline de datos: cómo se forman las tripletas top-mid-bottom

### 3.1 Dataset dinámico

Se usa el dataset:

- [data/dataset_swinir_interpolation.py](data/dataset_swinir_interpolation.py)

Y se activa desde:

- [data/select_dataset.py](data/select_dataset.py)

Este dataset escanea una carpeta con slices indexadas (por ejemplo, `slice_0.png`, `slice_1.png`, ...), y construye tripletas válidas:

- `top = j - h`
- `mid = j`
- `bottom = j + h`

Donde:

- `j` es el índice central.
- `h` es el gap, muestreado entre `min_gap` y `max_gap`.

En esta configuración:

- `min_gap = 1`
- `max_gap = 10`

Eso significa que el modelo ve interpolación a distintas separaciones axiales, no solo una distancia fija.

### 3.2 Entrada real al modelo

En `__getitem__`, el dataset convierte las imágenes a tensores y concatena top y bottom por canales:

- `x = cat(top, bottom)` con dimensión de canales `3 + 3 = 6`.

Devuelve además el objetivo:

- `target = mid`

Y metadatos útiles:

- `top_index`, `mid_index`, `bottom_index`, `gap`.

### 3.3 Muestreo por patches y tissue-aware

Durante entrenamiento, si `patch_size > 0`:

- Toma parches alineados en las tres imágenes (top/mid/bottom).
- Aplica aumentos geométricos consistentes (rotaciones/flip).

Con `tissue_aware=true`:

- Intenta priorizar parches con contenido de tejido (menos fondo blanco), usando umbral de intensidad y una proporción mínima de tejido.

Esto ayuda a que el modelo aprenda de zonas informativas y no desperdicie capacidad en áreas vacías.

## 4. ¿Cómo entra esto al modelo de entrenamiento (`plain2`)?

Se usa:

- [models/model_plain2.py](models/model_plain2.py)

`ModelPlain2`:

- Recibe `input` de 6 canales.
- Separa:
  - `L = input[:, :3, :, :]` (top)
  - `C = input[:, 3:, :, :]` (bottom)
- Hace forward como:
  - `E = netG(L, C)`

`E` es la estimación de la rebanada intermedia.

## 5. Arquitectura SwinIR usada aquí

La red generadora es:

- [models/network_swinir.py](models/network_swinir.py)

Instanciada desde:

- [models/select_network.py](models/select_network.py)

Con parámetros de este experimento:

- `in_chans=6`
- `out_chans=3`
- `embed_dim=180`
- `depths=[6,6,6,6,6,6]`
- `num_heads=[6,6,6,6,6,6]`
- `window_size=8`
- `mlp_ratio=2`
- `interpolation=true`

### 5.1 Estructura de alto nivel de SwinIR

SwinIR mantiene 3 bloques conceptuales:

1. Shallow feature extraction
2. Deep feature extraction
3. Image reconstruction

#### (1) Shallow feature extraction

- `conv_first`: Conv2D 3x3 que proyecta de `in_chans` a `embed_dim`.
- Aquí: de 6 canales a 180 canales de embedding local.

#### (2) Deep feature extraction

Se compone de múltiples **RSTB (Residual Swin Transformer Blocks)**.

Cada RSTB contiene capas Swin Transformer (self-attention local por ventanas) y conexión residual.

Flujo interno resumido:

- Patch embedding (tokenización por patches no superpuestos).
- Varias capas Swin con:
  - Window Multi-Head Self-Attention (W-MSA)
  - Shifted Window MSA (SW-MSA)
  - MLP + normalización
  - conexiones residuales
- Patch unembedding para volver a representación espacial.
- `conv_after_body` y residual global con la rama shallow.

#### (3) Reconstrucción

Como `interpolation=true`:

- No usa ramas de upsampling de SR (`pixelshuffle`, etc.).
- Usa `conv_last` para mapear de `embed_dim` a `out_chans=3`.

Resultado: una imagen RGB del mismo tamaño espacial de entrada.

## 6. ¿Usa Transformers? Sí, y así los aplica

Sí. El núcleo del modelo son bloques Swin Transformer.

### 6.1 Qué hace el self-attention aquí

En lugar de atención global sobre toda la imagen (costosa), SwinIR usa atención local en ventanas (`window_size=8`):

- Divide el feature map en ventanas 8x8.
- En cada ventana aplica multi-head self-attention para modelar relaciones contextuales locales.
- Alterna con ventanas desplazadas (shifted windows) para permitir intercambio de información entre ventanas vecinas.

Este patrón logra:

- Buen alcance contextual.
- Menor costo computacional que atención global completa.
- Buena captura de estructura fina (texturas, bordes, patrones histológicos).

### 6.2 Por qué sirve para interpolación de slices

La interpolación necesita inferir tejido faltante coherente entre dos cortes reales.

Con la entrada concatenada (top+bottom), el Transformer puede aprender correspondencias espaciales y patrones morfológicos para “sintetizar” el estado intermedio probable.

## 7. Flujo completo entrada -> salida

1. El dataset selecciona una tripleta `(top, mid, bottom)` con gap `h`.
2. Concatena `top` y `bottom` en un tensor de 6 canales.
3. `ModelPlain2` divide en dos tensores RGB y llama `netG(top, bottom)`.
4. SwinIR concatena internamente y procesa con:
   - conv inicial
   - RSTB (Swin Transformer)
   - conv final de reconstrucción
5. Obtiene `E` (slice intermedia estimada, 3 canales).
6. En entrenamiento, calcula pérdida L2 contra `mid` real.

## 8. Pérdida, optimización y evaluación

- Pérdida configurada: `l2` (MSE).
- Optimizador: Adam.
- Scheduler: MultiStepLR.

En evaluación periódica:

- Se calcula PSNR entre salida estimada y slice objetivo.
- Se registran también `gap` e índices `(top, mid, bottom)` para interpretar resultados por distancia axial.

Archivo principal:

- [main_train_psnr.py](main_train_psnr.py)

## 9. Diferencia con SwinIR original de super-resolución

SwinIR original fue popular para restauración 2D (SR, denoise, JPEG artifacts).

Aquí se reutiliza su backbone Transformer, pero adaptado a interpolación axial:

- Entrada dual (dos slices) en vez de una imagen degradada única.
- `in_chans=6`, `out_chans=3`.
- `interpolation=true`, `upscale=1`.
- Objetivo: estimar una slice faltante, no aumentar resolución.

## 10. Resumen corto

Este modelo implementa una **interpolación supervisada de corte intermedio** en histología 3D usando un **SwinIR modificado**. Toma dos slices reales (superior e inferior), las fusiona por canales y, mediante bloques **Swin Transformer con atención por ventanas desplazadas**, predice la slice central. Se entrena con pérdida L2 contra la slice intermedia real, utilizando muestreo dinámico de tripletas con gaps variables y estrategia tissue-aware para priorizar regiones informativas.
