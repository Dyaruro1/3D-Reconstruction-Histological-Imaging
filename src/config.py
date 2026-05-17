import os

ROOT_DIR   = r"C:\Users\ASUS STRIX\Documents"
PACIENTES  = ['Paciente2', 'Paciente3', 'Paciente4']
OUTPUT_DIR = r"C:\Users\ASUS STRIX\Documents\Entrenamiento_HE_Pacientes"
LOG_DIR    = os.path.join(OUTPUT_DIR, "logs")

CONFIG = {
    'img_size'     : 256,
    'batch_size'   : 8,
    'num_epochs'   : 100,
    'learning_rate': 3e-4,
    'train_split'  : 0.8,
    'num_workers'  : 2,
    'grad_clip'    : 1.0,
    'steps'        : [3, 5, 7, 11, 21, 35, 51],
    'seed'         : 42,
}
