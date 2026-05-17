# 🔬 Attention U-Net: Interpolación de Cortes Histológicos H&E

Repositorio para la interpolación de cortes de tejido con tinción Hematoxilina y Eosina (H&E) utilizando una arquitectura **Attention U-Net** e implementado con **PyTorch Lightning**.

Dadas dos imágenes microscópicas de cortes de tejido con una separación física (Corte A y Corte B), este modelo de Deep Learning predice sintéticamente el corte de tejido intermedio (Corte Medio) asegurando una alta coherencia morfológica y celular.

---

## 📂 Estructura del Proyecto

El código ha sido modularizado siguiendo las mejores prácticas de la industria para proyectos escalables de Deep Learning:

```text
Attention-Unet/
│
├── src/
│   ├── __init__.py           # Inicializador del módulo
│   ├── config.py             # Parámetros, rutas e hiperparámetros globales
│   ├── dataset.py            # Cargador de datos (PyTorch Dataset y Lightning DataModule)
│   ├── loss.py               # Función de pérdida customizada (L1 Loss + SSIM Loss)
│   ├── lightning_module.py   # Orquestador del entrenamiento (LightningModule)
│   ├── model.py              # Definición de la arquitectura (Attention U-Net)
│   └── utils.py              # Funciones auxiliares genéricas para parseo de rutas
│
├── Architecture_Explanation.md # Explicación matemática y paso a paso de la arquitectura
├── train.py                  # Script principal para iniciar el entrenamiento
└── README.md                 # Este archivo
```

---

## ⚙️ Requisitos y Dependencias

Para ejecutar este proyecto, asegúrate de tener instaladas las siguientes librerías:

* Python 3.8+
* PyTorch (Recomendado con soporte para CUDA/GPU)
* PyTorch Lightning (`pytorch-lightning`)
* TorchVision (`torchvision`)
* NumPy (`numpy`)
* Pillow (`Pillow` o `PIL`)
* TensorBoard (para la visualización de métricas y validaciones)

Puedes instalar los componentes clave de este modo:
```bash
pip install torch torchvision torchaudio pytorch-lightning numpy pillow tensorboard
```

---

## 🚀 Configuración y Uso

### 1. Configurar las rutas
Antes de iniciar el entrenamiento, debes actualizar las rutas a tus datasets locales. Abre el archivo `src/config.py` y modifica las siguientes variables según el entorno de tu máquina:

```python
ROOT_DIR   = r"C:\Tu\Ruta\Al\Dataset"
OUTPUT_DIR = r"C:\Tu\Ruta\De\Salida\Checkpoints"
```

El script asume por defecto la siguiente jerarquía de datos:
`ROOT_DIR / <Nombre_Paciente> / H&E_Stained_TilesB / H&E_Full_Slices / *.tif`

### 2. Ejecutar el Entrenamiento
Una vez configurado `config.py`, simplemente corre en la raíz del proyecto:

```bash
python train.py
```

El script registrará la información por consola y creará checkpoints automáticos del modelo en el ecosistema de TensorBoard cada pocos epoch.

### 3. Visualización con TensorBoard
Durante (o después) del entrenamiento, puedes observar gráficas de pérdida (Loss), PSNR, SSIM y comprobar las predicciones directamente sobre imágenes abriendo otra terminal en la ruta principal e ingresando:

```bash
tensorboard --logdir="Ruta_Output/logs"
```
Luego ve a `http://localhost:6006` en tu navegador.

---

## 🧠 Arquitectura y Diseño

El modelo principal es una red convolucional convolucional de tipo **U-Net** equipada con **Attention Gates (Mecanismo de Atención Espacial)**, la cual desecha áreas vacías o ruidosas del portaobjetos para enfocarse en reconstruir puramente elementos nucleares y citoplasmáticos.

Para optimizar texturas suaves (propias de la histología), se prescinde del puro Mean Squared Error (MSE), y se ajusta con una combinación lineal de **L1 Loss ($80\%$) y SSIM Loss ($20\%$)**. 

> 📄 **Nota:** Para un desglose matemático e interno ultra detallado, consulta el archivo [Architecture_Explanation.md](Architecture_Explanation.md).
