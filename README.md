# 3D Reconstruction from Histological Imaging

Repositorio de investigacion para interpolacion de cortes histologicos y reconstruccion volumetrica 3D mediante aprendizaje profundo.

Este proyecto implementa **HistoPath-InterpNet-v2**, una arquitectura orientada a generar un corte intermedio `I_{t=0.5}` a partir de dos cortes adyacentes `I_a` e `I_b` (por ejemplo, indices `i` e `i+2`).

---

## Tabla de contenido

1. [Resumen](#resumen)
2. [Contribuciones del metodo](#contribuciones-del-metodo)
3. [Arquitectura](#arquitectura)
4. [Estructura del repositorio](#estructura-del-repositorio)
5. [Requisitos e instalacion](#requisitos-e-instalacion)
6. [Preparacion de datos](#preparacion-de-datos)
7. [Entrenamiento](#entrenamiento)
8. [Inferencia](#inferencia)
9. [Metricas y evaluacion](#metricas-y-evaluacion)
10. [Reproducibilidad](#reproducibilidad)
11. [Troubleshooting](#troubleshooting)
12. [Limitaciones](#limitaciones)
13. [Como citar](#como-citar)
14. [Licencia](#licencia)

---

## Resumen

La tarea principal es reconstruir cortes histologicos faltantes entre dos secciones reales. Dado `I_a` e `I_b`, el modelo produce una prediccion RGB del corte intermedio con supervision de:

- perdida fotometrica (L1),
- similitud estructural (SSIM),
- perdida perceptual basada en caracteristicas UNI.

El pipeline esta adaptado a histologia: deforma y fusiona contenido de forma **morfologica** en vez de asumir movimiento rigido de pixeles.

---

## Contribuciones del metodo

- Backbone hibrido: tokens semanticos de UNI + piramide CNN ligera.
- Adaptacion eficiente de UNI mediante LoRA sobre capas qkv.
- Rama inter-frame por atencion EMA (sin flujo optico RAFT).
- Rama intra-frame con EfficientNet-B0 para enriquecer detalle local.
- Fase de sintesis full-resolution con decoder tipo UNet y refinamiento residual.
- Inferencia full-resolution por ventanas deslizantes con mezcla ponderada para reducir costuras.

---

## Arquitectura

### 1) Extraccion de caracteristicas

- `backbone.py`:
	- UNI ViT-L/16 (preentrenado en histologia) para semantica global.
	- Rama CNN en paralelo para detalle multi-escala.
	- Salida: mapa UNI + lista de mapas CNN (`f1..f4`).

### 2) Contexto intra-frame

- `intra_branch.py`:
	- Mejora `f1` (escala fina) con EfficientNet-B0 (features_only).

### 3) Correspondencia inter-frame

- `inter_branch.py`:
	- Modulo de atencion entre frames (EMA-style).
	- Sustituye RAFT porque la transicion entre laminas histologicas no es movimiento cinetico tradicional.

### 4) Fusion multi-escala

- `fusion.py`:
	- Proyeccion y mezcla suave por pesos de atencion.
	- Fusiona contexto semantico UNI y detalle CNN en representaciones intermedias.

### 5) Decodificacion y refinamiento

- `decoder.py`:
	- Decoder de sintesis full-resolution con bottleneck de atencion.
	- Cabezal de salida + refinamiento residual condicionado por `Ia` e `Ib`.

### 6) Funcion de costo

- `loss.py` (`HybridLoss`):
	- `0.40 * L1 + 0.40 * (1-SSIM) + 0.20 * L_perceptual_UNI`.

---

## Estructura del repositorio

```
.
|-- README.md
|-- requirements.txt
|-- checkpoints/
|-- data/
`-- histointerpnet/
		|-- __init__.py
		|-- backbone.py
		|-- dataset.py
		|-- decoder.py
		|-- fusion.py
		|-- inference.py
		|-- inter_branch.py
		|-- intra_branch.py
		|-- loss.py
		|-- train.py
		`-- utils.py
```

---

## Requisitos e instalacion

### Entorno recomendado

- Python 3.10+
- CUDA + GPU NVIDIA (recomendado para entrenamiento e inferencia full-res)
- Linux/WSL (tambien puede ejecutarse en Windows, ajustando rutas)

### Instalacion

1. Clonar repositorio:

```
git clone <URL_DEL_REPO>
cd 3D-Reconstruction-Histological-Imaging
```

2. Crear entorno virtual e instalar dependencias:

```
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

En Windows PowerShell:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Dependencia externa opcional: pesos EMA-VFI

El codigo permite cargar pesos externos para el modulo de atencion inter-frame con `--ema_weights`. Si no se proporcionan, el modulo se entrena/infiere con los pesos del checkpoint principal.

---

## Preparacion de datos

El `HistoInterpDataset` soporta dos formatos de entrada:

1. Volumen apilado `volume_rgb.tif`.
2. Coleccion de cortes 2D (`.tif`, `.tiff`, y tolerancia a `.tiif`) en orden numerico.

### Logica de tripletas

Para cada indice par `i`, se forma una tripleta:

- `Ia = slice[i]`
- `Igt = slice[i+1]`
- `Ib = slice[i+2]`

### Split actual en codigo

El split esta indexado por umbrales fijos:

- train: `i < 7354`
- val: `7354 <= i < 8928`
- test: `i >= 8928`

Nota: estos umbrales pueden requerir ajuste para otros datasets.

### Preprocesamiento aplicado

- Seleccion de parche por maxima varianza entre `n_candidates` candidatos.
- Normalizacion a rango `[-1, 1]`.
- Augmentacion de entrenamiento:
	- flips horizontal/vertical,
	- escalado fotometrico por canal.

---

## Entrenamiento

Script principal:

```
python -m histointerpnet.train --rgb_dir ./data/pca_bx_rgb --output_dir ./checkpoints/run_001
```

### Ejemplo recomendado

```
python -m histointerpnet.train \
	--rgb_dir ./data/pca_bx_rgb \
	--output_dir ./checkpoints/run_001 \
	--batch_size 4 \
	--patch_size 256 \
	--n_candidates 16 \
	--epochs 100 \
	--save_every 5 \
	--max_checkpoints 3
```

### Reanudar entrenamiento

```
python -m histointerpnet.train \
	--rgb_dir ./data/pca_bx_rgb \
	--output_dir ./checkpoints/run_001 \
	--resume ./checkpoints/run_001/ckpt_epoch0050.pt
```

### Reanudar con learning rate mas bajo (fine-tuning)

```
python -m histointerpnet.train \
	--rgb_dir ./data/pca_bx_rgb \
	--output_dir ./checkpoints/run_001 \
	--resume ./checkpoints/run_001/ckpt_epoch0050.pt \
	--epochs 120 \
	--lr_scale 0.2
```

### Argumentos principales de train

- `--rgb_dir`: ruta al dataset.
- `--output_dir`: carpeta de salida.
- `--batch_size`: tamano de batch (default: 4).
- `--patch_size`: tamano de parche (default: 256).
- `--n_candidates`: candidatos para seleccion por varianza (default: 16).
- `--epochs`: epocas (default: 100).
- `--ema_weights`: checkpoint opcional para IFA/EMA.
- `--log_every`: frecuencia de log en TensorBoard (default: 100).
- `--save_every`: guardar checkpoint cada N epocas (default: 5).
- `--max_checkpoints`: maximo de checkpoints a mantener (default: 3, `0` desactiva poda).
- `--num_workers`: workers de DataLoader (default: 4).
- `--no_amp`: desactiva mixed precision.
- `--lr_scale`: multiplicador global del LR para todos los grupos del optimizador (default: 1.0).
- `--resume`: reanudacion desde checkpoint.

### Salidas de entrenamiento

- Checkpoints: `ckpt_epochXXXX.pt`.
- Logs TensorBoard: `<output_dir>/tb`.

Visualizacion:

```
tensorboard --logdir ./checkpoints/run_001/tb
```

---

## Inferencia

Script principal:

```
python -m histointerpnet.inference --checkpoint <ckpt> --slice_a <ruta> --slice_b <ruta> --output <salida.tif>
```

### Ejemplo full-resolution (recomendado)

```
python -m histointerpnet.inference \
	--checkpoint ./checkpoints/run_001/ckpt_epoch0100.pt \
	--slice_a ./data/example/06550.tiff \
	--slice_b ./data/example/06552.tiff \
	--output ./data/output/06551_pred.tiff \
	--full_res \
	--patch_size 256 \
	--stride 64
```

### Inferencia con metricas (si hay ground truth)

```
python -m histointerpnet.inference \
	--checkpoint ./checkpoints/run_001/ckpt_epoch0100.pt \
	--slice_a ./data/example/06550.tiff \
	--slice_b ./data/example/06552.tiff \
	--output ./data/output/06551_pred.tiff \
	--gt ./data/example/06551.tiff \
	--full_res \
	--patch_size 256 \
	--stride 64
```

### Argumentos de inference

- `--checkpoint` (requerido): checkpoint entrenado.
- `--slice_a` (requerido): corte inicial.
- `--slice_b` (requerido): corte final.
- `--output` (requerido): archivo TIFF de salida (no carpeta).
- `--gt` (opcional): GT para calcular SSIM/PSNR/LPIPS.
- `--ema_weights` (opcional): pesos EMA externos.
- `--full_res` (flag): activa inferencia por ventanas deslizantes.
- `--stride`: salto de ventana en full-res (default: 128).
- `--patch_size`: tamano de parche (default: 256, divisible por 32).

### Reglas y validaciones importantes

- `patch_size > 0`.
- `patch_size % 32 == 0`.
- `stride > 0` y `stride <= patch_size`.
- `slice_a` y `slice_b` deben tener misma forma.
- En `--full_res`, si se usa `--gt`, la GT debe coincidir con el tamano de salida.

### Calidad vs velocidad en full-res

- Mayor calidad (menos costuras): `stride` pequeno (por ejemplo 64).
- Mayor velocidad: `stride` mas grande (por ejemplo 128 o 256).
- Mayor consumo de VRAM: `patch_size` grande (por ejemplo 512).

---

## Metricas y evaluacion

Cuando se pasa `--gt`, el script imprime:

- SSIM
- PSNR (dB)
- LPIPS

Estas metricas se calculan en `utils.py` sobre salida y GT en formato RGB uint8.

---

## Reproducibilidad

Para mayor control experimental:

- Fijar semillas de Python/NumPy/PyTorch.
- Registrar version de commit, argumentos y entorno (CUDA, drivers, GPU).
- Mantener protocolo fijo de split y preprocesamiento.
- Guardar configuraciones de entrenamiento junto a cada checkpoint.

Sugerencia practica: crear un archivo de configuracion por experimento dentro de `checkpoints/<run>/`.

---

## Troubleshooting

### 1) Error al descargar UNI (Hugging Face)

- Verificar conectividad y acceso al hub.
- Revisar version de `timm` y `huggingface_hub`.

### 2) Out Of Memory (CUDA)

- Reducir `--patch_size` (por ejemplo de 512 a 256).
- Reducir `--batch_size` en entrenamiento.
- Usar `--stride` mayor para inferencia full-res si necesitas menos carga.

### 3) No se encuentran datos

- Confirmar que `--rgb_dir` contiene `volume_rgb.tif` o slices `.tif/.tiff`.
- Verificar rutas absolutas/relativas y permisos de lectura.

### 4) Salida con artefactos de costura

- Activar `--full_res`.
- Disminuir `--stride` para aumentar solape.

### 5) Error de dimensiones entre slices

- Asegurar que `slice_a` y `slice_b` tengan el mismo tamano.

---

## Limitaciones

- Split de dataset codificado con umbrales fijos; no parametrizable por CLI en la version actual.
- No se incluye script dedicado de benchmark sobre set de test completo.
- Rendimiento y memoria dependen fuertemente del tamano de parche y la resolucion original.

---

## Como citar

Si usas este repositorio en trabajo academico, cita el proyecto y la version del codigo.

Plantilla BibTeX sugerida:

```
@misc{histointerpnet_v2,
	title        = {HistoPath-InterpNet-v2: Histological Slice Interpolation for 3D Reconstruction},
	author       = {Project Authors},
	year         = {2026},
	howpublished = {GitHub repository},
	note         = {Version v2}
}
```

---

## Licencia

Actualmente no se detecta un archivo `LICENSE` en el repositorio. Si planeas distribuir o reutilizar este codigo, se recomienda agregar una licencia explicita (por ejemplo MIT, Apache-2.0 o GPL) segun las necesidades del proyecto.

---

## Agradecimientos

- UNI foundation model (MahmoodLab).
- EMA-VFI (inspiracion para atencion inter-frame).
- Comunidad PyTorch y ecosistema open-source de vision computacional.
