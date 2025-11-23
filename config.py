import os

# --- Caminhos do Dataset ---
TRAIN_PATH = 'dataset_split/train/images'
VAL_PATH = 'dataset_split/val/images'
TEST_PATH = None

# --- Configurações do Modelo ---
CLASS_NAMES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',          # 0-9
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z' 
]

MODEL_NAME = 'yolo11n.pt' 
PROJECT_NAME = 'M3_PDI'
RUN_NAME = 'treino_v1_gpu'

EPOCHS = 100

# IMPORTANTE: 4GB de VRAM é "apertado".
# Tente 32. Se der erro de "Out of Memory", reduza para 16.
BATCH_SIZE = 32

IMG_SIZE = 640

DEVICE = '0'