# 🧠 Arquitectura Detallada de Attention U-Net para Interpolación Histológica (H&E)

Este documento proporciona un desglose exhaustivo y técnico del script `train_lightning_HE.py`. Analiza paso a paso el ciclo de vida del dato, la arquitectura de la red Attention U-Net capa por capa, las funciones de pérdida, optimizadores y la gestión del entrenamiento con PyTorch Lightning.

---

## 1. 📥 Flujo de Datos y Preprocesamiento

El objetivo de la red es tomar dos imágenes ("slice_A" y "slice_B") y generar una imagen intermedia ("slice_mid").

*   **Dataset (`HEInterpolationDataset`)**:
    *   Se extraen tripletes de imágenes a diferentes distancias (`steps = [3, 5, 7, 11, 21, 35, 51]`).
    *   Las imágenes son redimensionadas a `256 x 256` mediante interpolación **Bicúbica**.
    *   Se normalizan dividiendo por 255.0 para obtener valores en el rango `[0, 1]`.
    *   **Salida del Dataset**: Tensores `img_a`, `img_b` y `img_mid` de dimensionalidad `[3, 256, 256]` (Canales, Alto, Ancho).

---

## 2. 🏛️ Arquitectura de la Red: Attention U-Net

La red está encapsulada en la clase `AttentionUNet`.

### A. Preparación de la Entrada (Input)
```python
x = torch.cat([img_a, img_b], dim=1)
```
*   **Entrada real**: Un tensor que concatena `img_a` e `img_b` sobre la dimensión de los canales.
*   **Shape de entrada a la red**: `[Batch_Size, 6, 256, 256]` (3 canales RGB de A + 3 canales RGB de B).

### B. Bloques Constructivos

1.  **Bloque Convolucional (`ConvBlock`)**:
    *   Utilizado en cada nivel de contracción y expansión. Su objetivo es extraer y refinar características.
    *   **Secuencia**:
        1.  `ReflectionPad2d(1)`: Evita artefactos de borde usando el reflejo de la imagen en lugar de ceros.
        2.  `Conv2d (3x3)`: Filtros espaciales sin sesgo (`bias=False`).
        3.  `BatchNorm2d`: Normaliza activaciones por lote, clave para evitar "vanishing gradients".
        4.  `ReLU(inplace=True)`: Activación no lineal.
        5.  *Se repite todo el proceso anterior una vez más.*
    *   **Shape Output**: Mantiene la resolución espacial; cambia el número de canales según lo requerido.

2.  **Bloque de Expansión (`UpConv`)**:
    *   Se aleja del típico `ConvTranspose2d` y opta por una técnica que evita *checkerboard artifacts*.
    *   **Secuencia**:
        1.  `Upsample(scale_factor=2, mode='bilinear')`: Duplica el Alto y Ancho interpolando píxeles.
        2.  `ReplicationPad2d(1)` y `Conv2d (3x3)` + `BatchNorm` + `ReLU`: Refina espacialmente la imagen duplicada.

3.  **El Mecanismo de Atención (`AttentionGate`)**:
    *   Aplica atención puramente espacial. Filtra la conexión residual (*skip connection*) proveniente del Encoder (`x`) usando la señal densa semánticamente que sube por el Decoder (`g`).
    *   **Secuencia**:
        *   Proyecta `x` y `g` al mismo espacio de canales (`F_int`) con Convoluciones de `1x1`.
        *   Suma ambas representaciones (`g1 + x1`) y aplica un `ReLU`.
        *   Colapsa a 1 canal mediante otra Conv `1x1` y aplica `Sigmoid` para crear el **mapa de atención $\alpha \in [0, 1]$**.
        *   **Salida**: Es el mapa original `x` multiplicado elemento a elemento por $\alpha$. Las zonas no relevantes se apagan (tienden a 0).

### C. Diagrama de Flujo (Capa por Capa)

*Asumiendo input shape `(6, 256, 256)`*:

*   **Encoder (Bajada)**:
    *   `e1` = `enc1(x)` $\rightarrow$ Output `(64, 256, 256)`
    *   `pool1(e1)` = `MaxPool2d(2)` $\rightarrow$ Espacio se divide: `(64, 128, 128)`
    *   `e2` = `enc2(pool1)` $\rightarrow$ Output `(128, 128, 128)`
    *   `pool2(e2)` $\rightarrow$ `(128, 64, 64)`
    *   `e3` = `enc3(pool2)` $\rightarrow$ Output `(256, 64, 64)`
    *   `pool3(e3)` $\rightarrow$ `(256, 32, 32)`
    *   `e4` = `enc4(pool3)` $\rightarrow$ Output `(512, 32, 32)`
    *   `pool4(e4)` $\rightarrow$ `(512, 16, 16)`

*   **Bottleneck (Transición)**:
    *   `b` = `bottleneck(pool4)` $\rightarrow$ El nivel más profundo y denso: `(1024, 16, 16)`

*   **Decoder (Subida con Atención)**:
    *   *Nivel 4:*
        *   `d4_up = up4(b)` $\rightarrow$ Sube a `(512, 32, 32)`.
        *   `e4_att = ag4(g=d4_up, x=e4)` $\rightarrow$ Filtra `e4`. Output `(512, 32, 32)`.
        *   Se concatenan en dim=1 $\rightarrow$ `(1024, 32, 32)`.
        *   `d4 = dec4(concat)` $\rightarrow$ Regresa a `(512, 32, 32)`.
    *   *Nivel 3:*
        *   Lo mismo, sube a `(256, 64, 64)`.
    *   *Nivel 2:*
        *   Lo mismo, sube a `(128, 128, 128)`.
    *   *Nivel 1:*
        *   Lo mismo, sube a `(64, 256, 256)`.

*   **Salida Final**:
    *   `out_conv` = Conv de `1x1` mapeando 64 canales a 3 canales RGB.
    *   `torch.clamp(val, 0, 1)` restringe aritméticamente los valores para ser una imagen válida. Shape final: `(3, 256, 256)`.

---

## 3. 🎯 Funciones de Pérdida (Loss Functions)

El modelo está gobernado por una penalización híbrida altamente especializada en reconstrucción médica: la `CombinedLoss`.

$$ \text{Loss} = \alpha \cdot \text{L1\_Loss} + (1 - \alpha) \cdot \text{SSIM\_Loss} $$

Configurada con $\alpha = 0.8$:

1.  **L1 Loss (Mean Absolute Error) [80%]**:
    *   Penaliza el valor absoluto de la diferencia de color para cada píxel independientemente.
    *   **¿Por qué L1 y no MSE (L2)?**: L2 fuerza a la red a encontrar la media estadística matemática (generando imágenes borrosas). L1 forza al modelo a proponer estructuras nítidas.
2.  **SSIM Loss (Structural Similarity Index) [20%]**:
    *   La métrica de similitud estructural evalúa la "textura", agrupando una ventana espacial paramétrica de tamaño $11 \times 11$.
    *   Mide la Luminancia (media), Contraste (varianza) y Estructura (covarianza) entre el parche predicho y el parche real.
    *   Fórmula usada en el tensor: `1.0 - mean(SSIM_index)`. Maximizar la similitud equivale a minimizar esta métrica.

---

## 4. ⚙️ Optimizadores y Planificación de Tasa de Aprendizaje

Definidos dentro del bloque `configure_optimizers`:

1.  **Optimizador Principal: Adam**
    *   Tasa de aprendizaje base (Learning Rate o $LR$) predefinida en `3e-4` (0.0003). Es estándar y conservador para arquitecturas pesadas.
    *   Calcula de manera adaptativa los gradientes.
2.  **Scheduler: Cosine Annealing LR (`CosineAnnealingLR`)**
    *   Va decrementando la tasa de aprendizaje siguiendo una curva de coseno desde `3e-4` hasta un mínimo estricto de `1e-7` a lo largo de las `100` épocas estipuladas.
    *   **Beneficio**: Empujes amplios al inicio para esquivar mínimos locales, y reducciones finas al final para converger pacíficamente.

---

## 5. ⚡ Framework: PyTorch Lightning Module

La gestión de bajo nivel se delega a `pl.LightningModule`, manejando todo lo anterior del siguiente modo:

*   **Pasos Compartidos (`_shared_step`)**: En cada iteración evalúa el Loss (L1+SSIM) para los tensores generados y la imagen real. Además computa internamente **PSNR** (Relación señal-ruido en la reconstrucción) y métrica directa **SSIM**.
*   **Validación Extendida**: Cada 5 épocas, inyecta recortes de las predicciones en crudo directo a la bitácora de **TensorBoard**. Esto permite ver el progreso visual desde la interfaz gráfica sin interrumpir el entrenamiento.
*   **Trainer Configuration**:
    *   `precision='16-mixed'`: **Precisión Mixta (AMP)**. Usa coma flotante de 16 bits para activaciones rápidas y de 32 bits solo cuando hay riesgos de desbordamientos. Salva $50\%$ de memoria VRAM (lo que permite *Batch size* ampliado a 8 con tamaños $256x256$).
    *   **Early Stopping**: Detendrá la GPU automáticamente tras 15 paradas (épocas) donde la pérdida de validación no alcance un nuevo nivel mínimo, evitando así *Overfitting* (sobreajuste).
    *   **Clip de Gradientes** `grad_clip=1.0`: Previene que los gradientes "exploten" mediante un recorte duro si la red oscila bruscamente.
