# Interpolación de planos histológicos mediante AMT

### Descripción del método desarrollado

**Autor:** Daniel Yaruro Contreras
**Fecha:** agosto de 2026
**Documento:** descripción metodológica para revisión de dirección de tesis

---

## Resumen

Este documento describe el método que estoy desarrollando para reconstruir planos
faltantes o dañados en volúmenes de histología 3D de biopsias de próstata. El punto de
partida es AMT (*All-Pairs Multi-Field Transforms*), una red de interpolación de vídeo
presentada en CVPR 2023 [1], que he adaptado para que trabaje sobre planos histológicos en
lugar de fotogramas. La idea central es tratar el eje Z del volumen como si fuera el eje
temporal de un vídeo: dados dos planos reales separados por una cierta distancia, la red
estima el campo de deformación que lleva de uno al otro y genera los planos intermedios
deformando los originales.

Explico primero por qué esta analogía tiene sentido, después cómo funciona AMT por dentro,
y por último qué tuve que modificar para que funcionara con nuestros datos. Al final
resumo el estado actual de los resultados.
---
## 1    . Por qué un modelo de interpolación de vídeo

La interpolación de fotogramas (*video frame interpolation*) es un problema muy estudiado
en visión por computador: dados dos fotogramas consecutivos, generar uno intermedio que
sea coherente con el movimiento de la escena. Estructuralmente es el mismo problema que el
mío, cambiando el eje temporal por el eje Z.

No es una idea original. En julio de 2025 el grupo de Wirtz en Johns Hopkins publicó
InterpolAI en *Nature Methods* [5], donde aplican exactamente este planteamiento —
usando el modelo FILM de Google [6] — para rellenar secciones ausentes y reparar daños en
pilas de imágenes biomédicas. Sus resultados muestran que el enfoque preserva
características microanatómicas y recuentos celulares mejor que la interpolación lineal.
Ese trabajo es la principal referencia que valida la dirección que sigo, y también el
modelo con el que comparo.

Elegí AMT en lugar de FILM por tres motivos. Primero, es más reciente y reporta mejores
resultados en los benchmarks estándar [1]. Segundo, construye volúmenes de correlación
entre *todos los pares* de píxeles, lo que en principio le permite encontrar
correspondencias a mayor distancia; en nuestro caso, donde la morfología puede desplazarse
bastante entre planos separados, eso parecía una ventaja. Tercero, es una arquitectura
puramente convolucional y relativamente ligera, lo que importa porque todo el trabajo
tiene que caber en una sola GPU L4 de 24 GB.

Hay una diferencia conceptual que conviene dejar clara desde el principio, porque
condiciona todo lo demás. En un vídeo, el cambio entre fotogramas es **movimiento**: los
mismos objetos se desplazan. Entre dos planos histológicos, el cambio es **morfológico**:
una glándula no se mueve, sino que su sección transversal crece, se estrecha, se divide o
desaparece a medida que avanzamos en Z. El campo de deformación que estima la red modela
bien lo primero y solo aproximadamente lo segundo. Volveré sobre esto en la sección 6.

---

## 3. Cómo funciona AMT

![Arquitectura](figura_arquitectura_amt.jepg)

*Figura 1. Esquema del método. En amarillo, lo que añadí respecto a la arquitectura
original.*

### 3.1 La idea general: estimar deformación, no generar píxeles

Conviene entender desde el principio qué tipo de modelo es AMT, porque no es un generador
de imágenes. La red **no dibuja** el plano intermedio. Lo que hace es calcular, para cada
píxel del plano que quiere producir, de qué posición de $P_{sup}$ y de qué posición de
$P_{inf}$ debe copiar el color, y luego mezclar ambas copias.

Ese "de dónde copiar" se representa con un **campo de flujo**: una imagen de dos canales
donde cada píxel guarda un desplazamiento $(\Delta x, \Delta y)$. Aplicar ese campo a una
imagen se llama *warping* y consiste en deformarla siguiendo esos desplazamientos. La red
estima dos campos, uno hacia cada plano de referencia, y con ellos deforma los dos planos
reales hacia la posición intermedia.

La consecuencia práctica es importante: como la textura se copia de imágenes reales y
nítidas, la salida hereda esa nitidez en lugar de la borrosidad típica de los modelos que
sintetizan píxeles desde cero. La contrapartida es que la red solo puede reproducir lo que
existe en alguno de los dos planos de referencia.

### 3.2 Los dos aportes de AMT

El artículo original [1] plantea dos ideas sobre las que se construye todo lo demás.

**Correlación entre todos los pares.** Antes de estimar nada, la red codifica los dos
planos con un extractor de características tipo RAFT [7] y calcula el producto escalar
entre *cada* vector de características de un plano y *cada* vector del otro. El resultado
es un volumen de correlación que responde, para cualquier par de posiciones, a la pregunta
"¿cuánto se parecen estas dos zonas?". Cuando después la red necesita decidir hacia dónde
mover un píxel, consulta ese volumen en lugar de adivinar. La idea viene de RAFT, que la
introdujo para flujo óptico y ganó el premio al mejor artículo en ECCV 2020.

**Múltiples campos de flujo en lugar de uno.** El segundo aporte, y el que da nombre al
método (*multi-field*), es que la red no produce un único campo de deformación sino cinco.
Cada uno deforma los planos de referencia de una manera ligeramente distinta, generando
cinco versiones candidatas del plano intermedio, que después se combinan. La motivación en
el artículo es que un solo campo obliga a comprometerse con una única hipótesis de
correspondencia, mientras que varios permiten cubrir zonas ambiguas u ocluidas.

### 3.3 El recorrido completo de una predicción

Siguiendo la Figura 1, el proceso tiene tres etapas.

**Etapa 1 — características y correspondencia.** Los dos planos pasan por dos
codificadores en paralelo: uno tipo RAFT que produce un mapa a 1/8 de la resolución, y uno
piramidal heredado de IFRNet [8] que produce mapas a 1/2, 1/4, 1/8 y 1/16. Con los
primeros se construye el volumen de correlación bidireccional.

**Etapa 2 — estimación del flujo, de grueso a fino.** Aquí está el grueso del cálculo. La
red arranca en la escala más gruesa (1/16), donde `decoder4` produce un flujo inicial a
partir de las características de ambos planos y del valor de $t$. Después sube de escala en
tres pasos: `decoder3` a 1/8, `decoder2` a 1/4 y `decoder1` a resolución completa. En cada
escala hay un módulo de actualización iterativa que consulta el volumen de correlación en
las posiciones que indica el flujo actual y devuelve una corrección. Es un refinamiento
progresivo: el flujo grueso captura los desplazamientos grandes y las escalas finas ajustan
el detalle.

El último decodificador, `decoder1`, es el que produce los cinco campos de flujo, además de
una máscara que dice en cada píxel cuánto pesar el plano superior frente al inferior, y un
pequeño residuo de síntesis para corregir lo que el warping no puede resolver.

**Etapa 3 — deformación y mezcla.** Con los cinco pares de campos se generan cinco
versiones deformadas de cada plano de referencia. Cada una se combina con su máscara, y las
cinco resultantes se promedian y se pasan por un bloque convolucional final que produce el
plano interpolado.

Una observación sobre esa última mezcla, porque tiene consecuencias que he tenido que
analizar en detalle: el promedio de los cinco candidatos es **no ponderado**. Cuando los
cinco campos coinciden, promediarlos no hace daño. Cuando discrepan —lo que ocurre
justamente cuando la correspondencia es ambigua— el promedio de cinco hipótesis
desalineadas produce una imagen más suave que cualquiera de ellas.

---

## 4. Adaptación a los datos histológicos

Partí del código oficial de los autores [9] con los pesos preentrenados de AMT-L sobre
Vimeo-90K [10], que es el conjunto estándar de tripletas de vídeo. Sobre esa base hice tres
modificaciones, más el cambio de datos.

### 4.1 Construcción del conjunto de tripletas

Escribí un `Dataset` propio que, sobre el volumen ordenado de planos, construye tripletas
$(P_{sup}, P_{inf}, P_{j})$ para un conjunto configurable de separaciones. Uso el currículo
$g \in \{1, 3, 7, 15, 31, 49\}$, de modo que el modelo ve durante el entrenamiento desde el
caso trivial de un solo plano ausente hasta huecos de casi cincuenta.

Tres detalles del preprocesado que vale la pena mencionar. Los planos vienen nombrados con
cuatro o cinco dígitos según el índice, así que hay que ordenarlos numéricamente y no
alfabéticamente. Los planos que son mayoritariamente fondo blanco (los extremos del bloque,
donde ya no hay tejido) se descartan con un umbral sobre la fracción de píxeles claros;
esto elimina alrededor del 26 % del volumen. Y el entrenamiento se hace sobre recortes de
256 × 256 en lugar de planos completos, por memoria de GPU, con volteos y rotaciones de 90°
aplicados de forma idéntica a las tres imágenes de la tripleta.

La partición entre entrenamiento y validación es por bloques contiguos de planos, no
aleatoria, para que planos casi idénticos no acaben repartidos entre ambos conjuntos.

### 4.2 Condicionamiento por posición y separación

AMT ya admite un valor de $t$ arbitrario de forma nativa: lo recibe como un canal adicional
en `decoder4` y además lo usa para escalar los flujos al consultar la correlación. Esto no
hubo que añadirlo, solo pasarle el $t$ correcto de cada tripleta en lugar del 0.5 fijo que
usa el entrenamiento original con Vimeo-90K.

Lo que sí añadí fue un segundo canal con la separación $g$ normalizada, con la idea de que
el modelo pueda ajustar su comportamiento según cuán lejos estén los planos de referencia:
un hueco de dos planos y uno de cincuenta requieren desplazamientos de magnitud muy
distinta. La modificación es pequeña y está localizada en el `InitDecoder`, que pasa de
recibir $2c+1$ canales de entrada a $2c+2$. Para no perder el preentrenamiento, al cargar
los pesos originales expando ese tensor con un canal inicializado en cero, de modo que el
modelo arranca comportándose exactamente igual que el AMT original y es el ajuste fino el
que decide si usa la información nueva.

### 4.3 Función de pérdida

El entrenamiento original de AMT combina tres términos: una pérdida de reconstrucción de
Charbonnier, una pérdida ternaria de censo, y una supervisión directa sobre los campos de
flujo intermedios. Este último término necesita flujo óptico de referencia (archivos `.flo`
que Vimeo-90K proporciona), y en nuestro caso no existe tal cosa: no hay una noción de
"flujo verdadero" entre dos planos histológicos, ni forma de medirlo. Hubo que eliminarlo.

En su lugar uso una combinación de cuatro términos sobre la imagen final:

| Término | Qué mide | Motivación |
|---|---|---|
| L1 | error absoluto píxel a píxel | reconstrucción base |
| VGG perceptual | distancia entre activaciones de una VGG-16 preentrenada [11] | similitud de textura más allá del píxel |
| Gram / estilo | distancia entre matrices de Gram de esas activaciones | evita el emborronamiento en huecos grandes; receta tomada de FILM [6] |
| Sobel | diferencia entre gradientes | preserva contornos de núcleos y membranas |

Dos decisiones que tomé aquí y que conviene justificar. La VGG está recortada a las capas
tempranas y medias (relu1_2, relu2_2, relu3_3): las capas profundas codifican semántica de
objetos de ImageNet, que no tiene nada que ver con histología, mientras que las tempranas
funcionan como detectores genéricos de bordes y texturas. Y **no** incluí un término
adversarial, aunque habría mejorado la nitidez, porque un discriminador empuja al modelo a
generar estructura plausible aunque no exista. En un contexto diagnóstico, inventar una
glándula verosímil que no está en el tejido es un error mucho más grave que producir una
imagen algo más suave.

### 4.4 Entrenamiento

El ajuste fino se hace con AdamW, precisión mixta y recorte de gradiente, sobre una GPU
NVIDIA L4 en Lightning.ai. Partiendo de los pesos de Vimeo-90K, el modelo se reentrena
sobre tripletas histológicas con el currículo de separaciones equilibrado, de modo que
todas las separaciones estén igual de representadas (sin ese equilibrado, las separaciones
grandes dominan el muestreo por pura combinatoria).

---

## 5. Protocolo de evaluación

Comparo el modelo ajustado contra tres líneas base: interpolación lineal (la combinación
convexa $(1-t)P_{sup} + tP_{inf}$), interpolación por vecino más cercano, y el propio AMT
preentrenado sin ajuste fino. También contra InterpolAI [5], sobre exactamente las mismas
ventanas, que es la comparación relevante con el estado del arte del dominio.

Las métricas son las habituales: PSNR y MSE/MAE para el error de intensidad, SSIM [12] para
similitud estructural, y LPIPS [13] para similitud perceptual aprendida. Todo se reporta
**por separación**, nunca promediado sobre todas, porque la dificultad crece mucho con el
tamaño del hueco y un promedio global ocultaría esa dependencia.

El protocolo evalúa el plano central de cada ventana ($t = 0.5$), que es el caso más
desfavorable y el que usan los métodos con los que comparo.

---

## Referencias

[1] Z. Li, Z.-L. Zhu, L.-H. Han, Q. Hou, C.-L. Guo, M.-M. Cheng. "AMT: All-Pairs
Multi-Field Transforms for Efficient Frame Interpolation." *IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR)*, 2023. arXiv:2304.09790.
https://arxiv.org/abs/2304.09790

[2] W. Xie, N. P. Reder, C. F. Koyuncu, P. Leo, S. Hawley, H. Huang, C. Mao, N. Postupna,
S. Kang, R. Serafin, G. Gao, Q. Han, K. Bishop, L. Barner, P. Fu, J. Wright, C. Keene,
J. Vaughan, A. Janowczyk, … J. T. C. Liu. "3D pathology of prostate biopsies with
biochemical recurrence outcomes: raw H&E-analog datasets and image translation-assisted
segmentation in 3D (ITAS3D) datasets" (Version 1) [conjunto de datos]. *The Cancer Imaging
Archive*, 2023. https://doi.org/10.7937/44MA-GX21

Publicación asociada: W. Xie et al. "Prostate Cancer Risk Stratification via Nondestructive
3D Pathology with Deep Learning–Assisted Gland Analysis." *Cancer Research*, 82(2):334–345,
2021. https://doi.org/10.1158/0008-5472.CAN-21-2843

[3] A. K. Glaser, N. P. Reder, Y. Chen, E. F. McCarty, C. Yin, L. Wei, Y. Wang, L. D. True,
J. T. C. Liu. "Light-sheet microscopy for slide-free non-destructive pathology of large
clinical specimens." *Nature Biomedical Engineering*, 1:0084, 2017.
https://doi.org/10.1038/s41551-017-0084

[4] R. Serafin, W. Xie, A. K. Glaser, J. T. C. Liu. "FalseColor-Python: A rapid
intensity-leveling and digital-staining package for fluorescence-based slide-free digital
pathology." *PLoS ONE*, 15(10):e0233198, 2020.
https://doi.org/10.1371/journal.pone.0233198

[5] S. Joshi, A. Forjaz, K. S. Han, Y. Shen, V. Queiroga, F. A. Selaru, M. Gérard,
D. Xenes, J. Matelsky, B. Wester, A. Muñoz Barrutia, A. L. Kiemen, P.-H. Wu, D. Wirtz.
"InterpolAI: deep learning-based optical flow interpolation and restoration of biomedical
images for improved 3D tissue mapping." *Nature Methods*, 22(7):1556–1567, 2025.
https://doi.org/10.1038/s41592-025-02712-4

[6] F. Reda, J. Kontkanen, E. Tabellion, D. Sun, C. Pantofaru, B. Curless. "FILM: Frame
Interpolation for Large Motion." *European Conference on Computer Vision (ECCV)*, 2022.
arXiv:2202.04901. https://arxiv.org/abs/2202.04901

[7] Z. Teed, J. Deng. "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow."
*European Conference on Computer Vision (ECCV)*, 2020 (Best Paper Award). arXiv:2003.12039.
https://arxiv.org/abs/2003.12039

[8] L. Kong, B. Jiang, D. Luo, W. Chu, X. Huang, Y. Tai, C. Wang, J. Yang. "IFRNet:
Intermediate Feature Refine Network for Efficient Frame Interpolation." *CVPR*, 2022.
arXiv:2205.14620. https://arxiv.org/abs/2205.14620

[9] MCG-NKU. Código oficial de AMT. https://github.com/MCG-NKU/AMT

[10] T. Xue, B. Chen, J. Wu, D. Wei, W. T. Freeman. "Video Enhancement with Task-Oriented
Flow." *International Journal of Computer Vision*, 127(8):1106–1125, 2019.
https://doi.org/10.1007/s11263-018-01144-2

[11] J. Johnson, A. Alahi, L. Fei-Fei. "Perceptual Losses for Real-Time Style Transfer and
Super-Resolution." *ECCV*, 2016. arXiv:1603.08155. https://arxiv.org/abs/1603.08155

[12] Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. "Image Quality Assessment: From
Error Visibility to Structural Similarity." *IEEE Transactions on Image Processing*,
13(4):600–612, 2004. https://doi.org/10.1109/TIP.2003.819861

[13] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. "The Unreasonable
Effectiveness of Deep Features as a Perceptual Metric." *CVPR*, 2018. arXiv:1801.03924.
https://arxiv.org/abs/1801.03924
