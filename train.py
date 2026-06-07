import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping

from src.config import CONFIG, OUTPUT_DIR, LOG_DIR
from src.dataset import HEDataModule
from src.lightning_module import HEInterpolationModule

def main():
    # 1. Establecer la semilla general para asegurar la reproducibilidad
    pl.seed_everything(CONFIG['seed'], workers=True)
    
    # 2. Asegurarse de que los directorios de salida existan
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    print("--- Inicializando DataModule ---")
    # 3. Preparar el módulo de datos encargado de train/val splits y DataLoaders
    data_module = HEDataModule(CONFIG)
    
    print("--- Inicializando Modelo ---")
    # 4. Preparar el Lightning Module (que envuelve la AttentionUNet, Loss y Optimizadores)
    model = HEInterpolationModule(CONFIG)
    
    # 5. Configurar TensorBoard para registrar las métricas (y las imágenes generadas cada 5 épocas)
    logger = TensorBoardLogger(
        save_dir=os.path.dirname(LOG_DIR),
        name="logs",
        version="HE_Interpolation_Run" 
    )
    
    # 6. Definir Callbacks
    # ModelCheckpoint guarda los mejores pesos dependiendo del PSNR en la validación
    # Nombramos el archivo siguiendo el formato que ya tienes: best_HE_epochXX_psnrX.XX.ckpt
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(OUTPUT_DIR, "checkpoints"),
        filename='best_HE_epoch{epoch:02d}_psnr{val/psnr:.2f}',
        monitor='val/psnr',
        mode='max',          # Queremos maximizar el PSNR
        save_top_k=3,        # Guarda los 3 mejores
        save_last=True       # Guarda también la última época
    )
    
    # Permite ver cómo varía el learning rate con el scheduler (CosineAnnealingLR)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Early Stopping detiene el entrenamiento si el PSNR en validación no mejora tras 20 épocas
    early_stopping = EarlyStopping(
        monitor='val/psnr',
        patience=20,
        mode='max',
        verbose=True
    )
    
    # 7. Configurar el Entrenador (Trainer) de PyTorch Lightning
    trainer = pl.Trainer(
        max_epochs=CONFIG['num_epochs'],
        accelerator='auto',                   # Usa GPU automáticamente si está disponible
        devices=1,
        logger=logger,
        callbacks=[checkpoint_callback, lr_monitor, early_stopping],
        gradient_clip_val=CONFIG['grad_clip'],# Previene la explosión del gradiente
        log_every_n_steps=10,
        precision='16-mixed'              # (Opcional) Descomenta si usas GPU para que entrene mucho más rápido y gaste menos VRAM
    )
    
    # 8. Arrancar el entrenamiento
    print("--- Iniciando el entrenamiento ---")
    trainer.fit(model, datamodule=data_module)
    
    print(f"--- Entrenamiento completado. Los pesos mejores han sido guardados en {os.path.join(OUTPUT_DIR, 'checkpoints')} ---")

if __name__ == '__main__':
    main()
