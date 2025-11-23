import os
import shutil
import random
from glob import glob
from collections import defaultdict
from pathlib import Path


def get_plate_signature(annotation_path):
    """
    Lê o arquivo de anotação e retorna uma tupla representando a sequência da placa.
    Isso serve como identificador único da placa (ex: 'JOG-3324').

    Lógica:
    1. Ler cada linha (class_id x_center y_center w h).
    2. Armazenar (x_center, class_id).
    3. Ordenar pelo x_center (garante leitura da esquerda p/ direita).
    4. Retornar a sequência de class_ids.
    """
    signature = []
    try:
        with open(annotation_path, 'r') as f:
            lines = f.readlines()

        parsed_chars = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = parts[0]
                x_center = float(parts[1])
                parsed_chars.append((x_center, class_id))

        # Ordena pela posição X para garantir a sequência correta (ex: J-O-G...)
        parsed_chars.sort(key=lambda x: x[0])

        # Cria uma tupla imutável (assinatura) apenas com os IDs das classes
        signature = tuple(char[1] for char in parsed_chars)

    except Exception as e:
        print(f"Erro ao ler {annotation_path}: {e}")
        return None

    return signature


def split_dataset_grouped(source_dir, output_dir, split_ratio=0.8):
    """
    Separa o dataset garantindo que a mesma placa não apareça em treino e teste.
    """
    # 1. Configuração de diretórios
    dirs = {
        'train': {
            'images': os.path.join(output_dir, 'train', 'images'),
            'labels': os.path.join(output_dir, 'train', 'labels')
        },
        'val': {  # Usando 'val' para teste/validação
            'images': os.path.join(output_dir, 'val', 'images'),
            'labels': os.path.join(output_dir, 'val', 'labels')
        }
    }

    for split in dirs:
        for dtype in dirs[split]:
            os.makedirs(dirs[split][dtype], exist_ok=True)

    # 2. Agrupamento das Imagens
    # Estrutura: { (19, 25, 16...): ['arquivo1', 'arquivo2'] }
    plates_groups = defaultdict(list)

    # Busca todos os arquivos .txt
    annotation_files = glob(os.path.join(source_dir, "*.txt"))

    print(f"Encontrados {len(annotation_files)} arquivos de anotação. Processando...")

    for txt_file in annotation_files:
        base_name = os.path.splitext(os.path.basename(txt_file))[0]
        img_file = None

        # Verifica extensões comuns de imagem
        for ext in ['.jpg', '.png', '.jpeg']:
            possible_img = os.path.join(source_dir, base_name + ext)
            if os.path.exists(possible_img):
                img_file = possible_img
                break

        if img_file:
            signature = get_plate_signature(txt_file)
            if signature:
                plates_groups[signature].append((img_file, txt_file))
        else:
            print(f"Aviso: Imagem não encontrada para {txt_file}")

    # 3. Divisão dos Grupos (Splitting)
    unique_plates = list(plates_groups.keys())
    random.shuffle(unique_plates)

    split_idx = int(len(unique_plates) * split_ratio)
    train_plates = unique_plates[:split_idx]
    val_plates = unique_plates[split_idx:]

    print(f"\nTotal de Placas Únicas: {len(unique_plates)}")
    print(f"Placas para Treino: {len(train_plates)}")
    print(f"Placas para Teste: {len(val_plates)}")

    # 4. Movendo os arquivos
    def move_files(plate_keys, destination_group):
        count = 0
        for plate in plate_keys:
            files_list = plates_groups[plate]  # Lista de tuplas (img, txt) dessa placa
            for img_path, txt_path in files_list:
                # Copia Imagem
                shutil.copy(img_path, dirs[destination_group]['images'])
                # Copia Label
                shutil.copy(txt_path, dirs[destination_group]['labels'])
                count += 1
        return count

    train_count = move_files(train_plates, 'train')
    val_count = move_files(val_plates, 'val')

    print(f"\nOperação concluída!")
    print(f"Arquivos copiados para Treino: {train_count}")
    print(f"Arquivos copiados para Teste: {val_count}")
    print(f"Dados salvos em: {output_dir}")


# --- Configuração de Execução ---
if __name__ == "__main__":
    # Substitua pelo caminho da sua pasta original contendo imagens e txts misturados
    PASTA_ORIGEM = "./dataset/dataset"

    # Onde os dados organizados serão salvos
    PASTA_DESTINO = "./dataset_split"

    # Proporção de treino (0.8 = 80% treino, 20% teste)
    RATIO = 0.8

    if os.path.exists(PASTA_ORIGEM):
        split_dataset_grouped(PASTA_ORIGEM, PASTA_DESTINO, RATIO)
    else:
        print(f"Erro: A pasta de origem '{PASTA_ORIGEM}' não existe. Crie a pasta e coloque as imagens/txts nela.")