import os
from ultralytics import YOLO


def generate_report(model, yaml_path, project, name):
    """
    Avalia o modelo, calcula métricas e gera um relatório textual.
    """
    print("Starting evaluation on validation set...")

    # Executa a validação
    metrics = model.val(
        data=yaml_path,
        split='val',
        project=project,
        name=name,
        plots=True
    )

    # Extração de métricas
    # map50-95 é a métrica padrão da indústria para 'IoU' geral (média de vários thresholds)
    map50_95 = metrics.box.map
    map50 = metrics.box.map50
    precision = metrics.box.mp  # Mean Precision
    recall = metrics.box.mr  # Mean Recall

    # Cálculo aproximado do F1-Score médio
    # F1 = 2 * (P * R) / (P + R)
    f1_score = 0
    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)

    # Caminho onde a matriz de confusão foi salva pela Ultralytics
    save_dir = metrics.save_dir
    confusion_matrix_path = os.path.join(save_dir, 'confusion_matrix.png')

    # Criação do texto do relatório
    report_text = f"""
    ================================================
    RELATÓRIO DE AVALIAÇÃO DO MODELO YOLOv11
    ================================================
    Modelo Base: {model.ckpt_path if hasattr(model, 'ckpt_path') else 'Custom'}

    MÉTRICAS GERAIS (Média entre todas as classes):
    ------------------------------------------------
    Precision (Precisão): {precision:.4f}
    Recall (Revocação)  : {recall:.4f}
    F1-Score (Aprox.)   : {f1_score:.4f}
    mAP50 (IoU > 0.5)   : {map50:.4f}
    mAP50-95 (IoU Var.) : {map50_95:.4f}

    MATRIZ DE CONFUSÃO:
    ------------------------------------------------
    A matriz de confusão visual foi gerada e salva em:
    {confusion_matrix_path}

    Para visualizar a matriz, abra o arquivo de imagem acima.
    ================================================
    """

    # Salvar relatório em arquivo
    report_file = os.path.join(save_dir, 'metrics_report.txt')
    with open(report_file, 'w') as f:
        f.write(report_text)

    print(report_text)
    print(f"Report saved to: {report_file}")