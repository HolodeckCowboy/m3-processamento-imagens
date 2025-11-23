import subprocess
import sys
import os


def run_command(args_list, description):
    """
    Executa comandos passando uma lista de argumentos.
    Isso evita erros com espaços em caminhos (ex: 'Área de Trabalho').
    """
    print(f"--- {description} ---")
    try:
        # shell=False é mais seguro e resolve o problema dos espaços automaticamente
        subprocess.check_call(args_list, shell=False)
        print(f"✔ Sucesso: {description}\n")
    except subprocess.CalledProcessError:
        print(f"❌ Erro: Falha ao executar '{description}'.")
        sys.exit(1)


def main():
    print("=== Iniciando Configuração do Ambiente OCR YOLOv11 ===\n")

    # Caminho do executável Python atual (com aspas implícitas pelo subprocess)
    py_exec = sys.executable

    # 1. Atualizar pip
    run_command([py_exec, "-m", "pip", "install", "--upgrade", "pip"], "Atualizando pip")

    # 2. Desinstalar versões antigas do torch
    print("--- Verificando instalações antigas do Torch ---")
    # Aqui usamos subprocess.run sem check para não travar se não houver nada para desinstalar
    subprocess.run([py_exec, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"], shell=False)
    print("✔ Limpeza concluída (se existiam)\n")

    # 3. Instalar PyTorch com suporte a CUDA 12.4 (Versão GPU)
    # Nota: Argumentos com flags (--index-url) devem ser itens separados na lista
    torch_args = [
        py_exec, "-m", "pip", "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu124"
    ]
    run_command(torch_args, "Instalando PyTorch com suporte a GPU (CUDA 12.4)")

    # 4. Instalar as outras dependências do arquivo requirements.txt
    if os.path.exists("requirements.txt"):
        req_args = [py_exec, "-m", "pip", "install", "-r", "requirements.txt"]
        run_command(req_args, "Instalando bibliotecas auxiliares")
    else:
        print("❌ Erro: Arquivo requirements.txt não encontrado.")
        sys.exit(1)

    print("=== Instalação Concluída com Sucesso! ===")
    print("Para testar, execute: python main.py")


if __name__ == "__main__":
    main()