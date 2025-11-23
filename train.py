from ultralytics import YOLO
from config import MODEL_NAME, EPOCHS, BATCH_SIZE, IMG_SIZE, DEVICE, PROJECT_NAME, RUN_NAME
import torch


def train_yolo(yaml_path):
    """
    Inicia o treinamento do modelo YOLOv11 com otimizações de GPU.
    """
    # Verificação extra de segurança
    if DEVICE == '0' and not torch.cuda.is_available():
        print("AVISO: PyTorch não encontrou a GPU. Verifique a instalação do torch+cuda.")

    print(f"Loading model: {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)

    print(f"Starting training on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...")

    results = model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=PROJECT_NAME,
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        workers=4,  # 4 é seguro para não sobrecarregar a CPU enquanto a GPU trabalha
        cache=True,  # Mantém imagens na RAM para não ler do disco toda hora
        amp=True,  # (Automatic Mixed Precision) Essencial para RTX 3050. Acelera e economiza VRAM.
        patience=20,  # Para se não melhorar em 20 épocas
        optimizer='auto'
    )

    print("Training finished.")
    return model