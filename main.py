from config import TRAIN_PATH, VAL_PATH, PROJECT_NAME, RUN_NAME
from data_utils import create_data_yaml
from train import train_yolo
from evaluate import generate_report
import sys
import torch
from config import DEVICE


def check_environment():
    """Verifica se o ambiente está pronto para treinamento em GPU."""
    print("Verificando ambiente de execução...")

    # Verifica se o torch consegue ver a GPU
    if not torch.cuda.is_available():
        print("\n❌ ERRO CRÍTICO: PyTorch não está detectando a GPU.")
        print("O treinamento será extremamente lento ou falhará.")
        print("SOLUÇÃO: Execute 'python install.py' para corrigir as bibliotecas.\n")
        sys.exit(1)  # Encerra o programa

    # Verifica se a configuração pede GPU mas ela não está disponível
    if DEVICE == '0' and not torch.cuda.is_available():
        print(f"\n❌ ERRO DE CONFIGURAÇÃO: config.py pede DEVICE='0', mas não há GPU detectada.")
        sys.exit(1)

    print(f"✔ Ambiente verificado: {torch.cuda.get_device_name(0)} pronta para uso.\n")


def main():
    check_environment()
    # 1. Adaptar dataset
    yaml_path = create_data_yaml(TRAIN_PATH, VAL_PATH)

    # 2. Treinar o Modelo
    model = train_yolo(yaml_path)

    # 3 & 4. Produzir Relatório e Matriz de Confusão
    # O objeto 'model' retornado pelo treinamento já contém os pesos carregados
    generate_report(model, yaml_path, PROJECT_NAME, RUN_NAME)


if __name__ == "__main__":
    main()
