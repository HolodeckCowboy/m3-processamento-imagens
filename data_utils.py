import yaml
import os
from config import CLASS_NAMES


def create_data_yaml(train_path, val_path, test_path=None, output_file='dataset.yaml'):
    """
    Cria o arquivo YAML de configuração do dataset exigido pela Ultralytics.
    """
    print(f"Creating dataset configuration file: {output_file}...")

    data = {
        'path': os.getcwd(),  # Caminho base (opcional, dependendo da estrutura)
        'train': train_path,
        'val': val_path,
        'names': {i: name for i, name in enumerate(CLASS_NAMES)}
    }

    if test_path:
        data['test'] = test_path

    with open(output_file, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)

    print("dataset.yaml created successfully.")
    return output_file