"""
Comparação visual e quantitativa entre YOLOv8 e Faster R-CNN.

A comparação quantitativa utiliza o conjunto de validação do RDD2022,
com as mesmas imagens e anotações para os dois modelos.
"""

import os
import csv
import json
import time
import datetime
from pathlib import Path
from collections import defaultdict

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as F
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    caminho = Path(os.getenv(nome, padrao))
    return caminho if caminho.is_absolute() else ROOT / caminho


DIR_DATASET = caminho_env("DATASET_DIR", "./dataset_rdd")
DIR_IMAGENS = caminho_env("TEST_IMAGES_DIR", "./imagens_teste")
DIR_RESULTADOS = caminho_env("RESULTS_DIR", "./resultados") / "comparacoes"
DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")

IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", 640))
CONF_MIN = float(os.getenv("CONF_THRESHOLD", 0.05))
DEVICE = os.getenv("DEVICE", "auto").lower()

if DEVICE == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA foi solicitada, mas não está disponível.")

CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40",
}
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
AP_CONF_THRESHOLD = 0.001
EXTENSOES = {".jpg", ".jpeg", ".png", ".jfif", ".webp", ".bmp"}


def caminho_longo(caminho):
    """Suporte a caminhos longos no Windows."""
    caminho = str(caminho.resolve())
    if os.name == "nt" and not caminho.startswith("\\\\?\\"):
        return "\\\\?\\" + caminho
    return caminho


def localizar_checkpoint(modelo, nome_arquivo):
    """Localiza o checkpoint do treinamento mais recente."""
    pasta_modelo = DIR_MODELS / modelo
    if not pasta_modelo.is_dir():
        raise FileNotFoundError(f"Pasta de treinamentos não encontrada: {pasta_modelo}")

    treinamentos = [
        pasta for pasta in pasta_modelo.iterdir()
        if pasta.is_dir() and (pasta / nome_arquivo).is_file()
    ]
    if not treinamentos:
        raise FileNotFoundError(
            f"Nenhum checkpoint {nome_arquivo} encontrado em {pasta_modelo}"
        )

    treinamento = max(treinamentos, key=lambda pasta: pasta.stat().st_mtime)
    checkpoint = treinamento / nome_arquivo
    print(f"Treinamento selecionado ({modelo}): {treinamento.name}")
    return checkpoint


def carregar_modelos():
    """Carrega os pesos mais recentes dos dois modelos."""
    pesos_yolo = localizar_checkpoint("yolo", "yolo_model.pt")
    pesos_faster = localizar_checkpoint("faster", "faster_model.pth")

    print(f"\nCarregando YOLO: {pesos_yolo.name}")
    yolo = YOLO(str(pesos_yolo))

    print("Carregando Faster R-CNN.")
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    faster = fasterrcnn_resnet50_fpn(
        weights=None,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
        box_score_thresh=AP_CONF_THRESHOLD,
    )
    faster.roi_heads.box_predictor = FastRCNNPredictor(
        faster.roi_heads.box_predictor.cls_score.in_features, 5
    )
    estado = torch.load(pesos_faster, map_location=DEVICE, weights_only=False)
    faster.load_state_dict(estado)
    faster.to(DEVICE)
    faster.eval()

    return yolo, faster, pesos_yolo, pesos_faster


def sincronizar_gpu():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def detectar(imagem, modelo, eh_yolo, confianca=CONF_MIN):
    """Executa inferência e retorna caixas, classes e confiança."""
    deteccoes = []

    if eh_yolo:
        resultados = modelo.predict(
            imagem,
            imgsz=IMAGE_SIZE,
            conf=confianca,
            max_det=100,
            device=DEVICE,
            verbose=False,
        )
        for resultado in resultados:
            for caixa in resultado.boxes:
                deteccoes.append({
                    "box": caixa.xyxy[0].detach().cpu().tolist(),
                    "class_id": int(caixa.cls[0]),
                    "score": float(caixa.conf[0]),
                })
    else:
        imagem_tensor = F.to_tensor(imagem).to(DEVICE)
        with torch.no_grad():
            resultado = modelo([imagem_tensor])[0]

        for caixa, score, classe in zip(
            resultado["boxes"], resultado["scores"], resultado["labels"]
        ):
            score = float(score.item())
            if score >= confianca:
                deteccoes.append({
                    "box": caixa.detach().cpu().tolist(),
                    "class_id": int(classe.item()) - 1,
                    "score": score,
                })

    return [
        item for item in deteccoes
        if 0 <= item["class_id"] < len(CLASS_NAMES)
    ]


def carregar_anotacoes(caminho_label, largura, altura):
    """Lê anotações YOLO e converte caixas para coordenadas xyxy."""
    caixas = defaultdict(list)
    if not caminho_label.is_file():
        raise FileNotFoundError(f"Anotação não encontrada: {caminho_label}")

    for linha in caminho_label.read_text(encoding="utf-8").splitlines():
        partes = linha.split()
        if len(partes) < 5:
            continue
        try:
            classe, cx, cy, w, h = map(float, partes[:5])
        except ValueError:
            continue

        if not classe.is_integer() or int(classe) not in CLASS_NAMES:
            continue
        if w <= 0 or h <= 0:
            continue

        x1 = max(0.0, (cx - w / 2) * largura)
        y1 = max(0.0, (cy - h / 2) * altura)
        x2 = min(float(largura), (cx + w / 2) * largura)
        y2 = min(float(altura), (cy + h / 2) * altura)
        if x2 > x1 and y2 > y1:
            caixas[int(classe)].append([x1, y1, x2, y2])

    return caixas


def calcular_iou(caixa_a, caixa_b):
    """Calcula IoU entre duas caixas xyxy."""
    x1 = max(caixa_a[0], caixa_b[0])
    y1 = max(caixa_a[1], caixa_b[1])
    x2 = min(caixa_a[2], caixa_b[2])
    y2 = min(caixa_a[3], caixa_b[3])

    intersecao = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, caixa_a[2] - caixa_a[0]) * max(0.0, caixa_a[3] - caixa_a[1])
    area_b = max(0.0, caixa_b[2] - caixa_b[0]) * max(0.0, caixa_b[3] - caixa_b[1])
    uniao = area_a + area_b - intersecao
    return intersecao / uniao if uniao > 0 else 0.0


def avaliar_correspondencias(predicoes, anotacoes, classe, limiar_iou, confianca=None):
    """Associa previsões aos objetos reais por IoU, sem repetir correspondências."""
    total_gt = sum(len(item.get(classe, [])) for item in anotacoes)
    candidatos = []

    for indice, deteccoes in enumerate(predicoes):
        for deteccao in deteccoes:
            if deteccao["class_id"] != classe:
                continue
            if confianca is not None and deteccao["score"] < confianca:
                continue
            candidatos.append((deteccao["score"], indice, deteccao["box"]))

    candidatos.sort(key=lambda item: item[0], reverse=True)
    encontrados = [set() for _ in anotacoes]
    verdadeiros = []
    falsos = []

    for score, indice, caixa in candidatos:
        caixas_reais = anotacoes[indice].get(classe, [])
        melhor_iou = 0.0
        melhor_indice = None

        for indice_gt, caixa_real in enumerate(caixas_reais):
            if indice_gt in encontrados[indice]:
                continue
            iou = calcular_iou(caixa, caixa_real)
            if iou > melhor_iou:
                melhor_iou = iou
                melhor_indice = indice_gt

        if melhor_indice is not None and melhor_iou >= limiar_iou:
            encontrados[indice].add(melhor_indice)
            verdadeiros.append(1)
            falsos.append(0)
        else:
            verdadeiros.append(0)
            falsos.append(1)

    return verdadeiros, falsos, total_gt


def calcular_ap(verdadeiros, falsos, total_gt):
    """Calcula Average Precision pela área sob a curva precisão-recall."""
    if total_gt == 0:
        return None
    if not verdadeiros:
        return 0.0

    acumulado_tp = []
    acumulado_fp = []
    soma_tp = soma_fp = 0

    for tp, fp in zip(verdadeiros, falsos):
        soma_tp += tp
        soma_fp += fp
        acumulado_tp.append(soma_tp)
        acumulado_fp.append(soma_fp)

    recalls = [valor / total_gt for valor in acumulado_tp]
    precisions = [
        tp / (tp + fp) if tp + fp else 0.0
        for tp, fp in zip(acumulado_tp, acumulado_fp)
    ]

    recalls = [0.0] + recalls + [1.0]
    precisions = [0.0] + precisions + [0.0]

    for indice in range(len(precisions) - 2, -1, -1):
        precisions[indice] = max(precisions[indice], precisions[indice + 1])

    ap = 0.0
    for indice in range(1, len(recalls)):
        if recalls[indice] != recalls[indice - 1]:
            ap += (recalls[indice] - recalls[indice - 1]) * precisions[indice]
    return ap


def calcular_metricas(predicoes, anotacoes):
    """Calcula Precision, Recall, mAP50 e mAP50-95 por classe e no geral."""
    por_classe = {}
    ap_por_limiar = {limiar: [] for limiar in IOU_THRESHOLDS}
    total_tp = total_fp = total_gt = 0

    for classe, nome in CLASS_NAMES.items():
        tp50, fp50, quantidade_gt = avaliar_correspondencias(
            predicoes, anotacoes, classe, 0.50, CONF_MIN
        )
        tp_count = sum(tp50)
        fp_count = sum(fp50)
        total_tp += tp_count
        total_fp += fp_count
        total_gt += quantidade_gt

        precisao = tp_count / (tp_count + fp_count) if tp_count + fp_count else 0.0
        recall = tp_count / quantidade_gt if quantidade_gt else 0.0

        aps = []
        for limiar in IOU_THRESHOLDS:
            tp, fp, gt = avaliar_correspondencias(
                predicoes, anotacoes, classe, limiar
            )
            ap = calcular_ap(tp, fp, gt)
            if ap is not None:
                aps.append(ap)
                ap_por_limiar[limiar].append(ap)

        por_classe[nome] = {
            "precision": precisao,
            "recall": recall,
            "map50": aps[0] if aps else None,
            "map50_95": sum(aps) / len(aps) if aps else None,
            "instances": quantidade_gt,
        }

    classes_validas = [
        item for item in por_classe.values() if item["instances"] > 0
    ]
    precision_geral = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall_geral = total_tp / total_gt if total_gt else 0.0

    map50_valores = ap_por_limiar[0.5]
    todos_aps = [valor for valores in ap_por_limiar.values() for valor in valores]

    geral = {
        "precision": precision_geral,
        "recall": recall_geral,
        "map50": sum(map50_valores) / len(map50_valores) if map50_valores else 0.0,
        "map50_95": sum(todos_aps) / len(todos_aps) if todos_aps else 0.0,
        "instances": total_gt,
    }

    return {"geral": geral, "classes": por_classe}


def medir_inferencia(caminhos, modelo, eh_yolo):
    """Mede tempo médio de inferência, excluindo carregamento e leitura."""
    tempos = []
    for caminho in caminhos:
        with Image.open(caminho) as original:
            imagem = original.convert("RGB")
        sincronizar_gpu()
        inicio = time.perf_counter()
        detectar(imagem, modelo, eh_yolo, AP_CONF_THRESHOLD)
        sincronizar_gpu()
        tempos.append(time.perf_counter() - inicio)

    return {
        "tempo_medio_ms": (sum(tempos) / len(tempos)) * 1000 if tempos else 0.0,
        "fps": len(tempos) / sum(tempos) if tempos and sum(tempos) > 0 else 0.0,
    }


def avaliar_modelos(yolo, faster):
    """Avalia os dois modelos no mesmo conjunto de validação."""
    pasta_imagens = DIR_DATASET / "val" / "images"
    pasta_labels = DIR_DATASET / "val" / "labels"

    if not pasta_imagens.is_dir() or not pasta_labels.is_dir():
        raise FileNotFoundError(
            "A avaliação exige dataset_rdd/val/images e dataset_rdd/val/labels."
        )

    caminhos = sorted(
        p for p in pasta_imagens.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES
    )
    if not caminhos:
        raise ValueError(f"Nenhuma imagem encontrada em {pasta_imagens}")

    print(f"\nAvaliação quantitativa: {len(caminhos)} imagens de validação.")
    predicoes_yolo, predicoes_faster, anotacoes = [], [], []

    for indice, caminho in enumerate(caminhos, start=1):
        print(f"\rValidando {indice}/{len(caminhos)}: {caminho.name}", end="", flush=True)
        with Image.open(caminho) as original:
            imagem = original.convert("RGB")

        largura, altura = imagem.size
        anotacoes.append(
            carregar_anotacoes(pasta_labels / f"{caminho.stem}.txt", largura, altura)
        )
        predicoes_yolo.append(detectar(imagem, yolo, True, AP_CONF_THRESHOLD))
        predicoes_faster.append(detectar(imagem, faster, False, AP_CONF_THRESHOLD))

    print("\nCalculando métricas...")
    metricas_yolo = calcular_metricas(predicoes_yolo, anotacoes)
    metricas_faster = calcular_metricas(predicoes_faster, anotacoes)

    print("Medindo velocidade de inferência...")
    velocidade_yolo = medir_inferencia(caminhos, yolo, True)
    velocidade_faster = medir_inferencia(caminhos, faster, False)

    return {
        "quantidade_imagens": len(caminhos),
        "metricas": {"yolo": metricas_yolo, "faster": metricas_faster},
        "velocidade": {"yolo": velocidade_yolo, "faster": velocidade_faster},
    }


def desenhar_comparativo(caminho, deteccoes_yolo, deteccoes_faster, pasta_saida):
    """Desenha os resultados dos modelos lado a lado."""
    with Image.open(caminho) as imagem:
        imagem = imagem.convert("RGB")

    largura, altura = imagem.size
    canvas = Image.new("RGB", (largura * 2, altura), "white")
    canvas.paste(imagem, (0, 0))
    canvas.paste(imagem, (largura, 0))
    desenho = ImageDraw.Draw(canvas)

    try:
        fonte = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        fonte = ImageFont.load_default()

    def desenhar_caixas(deteccoes, deslocamento, cor):
        for deteccao in deteccoes:
            x1, y1, x2, y2 = deteccao["box"]
            caixa = [x1 + deslocamento, y1, x2 + deslocamento, y2]
            desenho.rectangle(caixa, outline=cor, width=2)
            texto = (
                f"{CLASS_NAMES[deteccao['class_id']]} "
                f"{deteccao['score']:.2f}"
            )
            medidas = desenho.textbbox((0, 0), texto, font=fonte)
            altura_texto = medidas[3] - medidas[1]
            largura_texto = medidas[2] - medidas[0]
            desenho.rectangle(
                [caixa[0], caixa[1] - altura_texto - 4,
                 caixa[0] + largura_texto + 4, caixa[1]],
                fill=cor,
            )
            desenho.text(
                (caixa[0] + 2, caixa[1] - altura_texto - 2),
                texto, fill="white", font=fonte,
            )

    desenhar_caixas(deteccoes_yolo, 0, "red")
    desenhar_caixas(deteccoes_faster, largura, "blue")
    desenho.text((10, 10), "YOLOv8", fill="red", font=fonte)
    desenho.text((largura + 10, 10), "Faster R-CNN", fill="blue", font=fonte)

    destino = pasta_saida / f"comparativo_{caminho.stem}_{caminho.suffix[1:]}.jpg"
    canvas.save(caminho_longo(destino), quality=90)


def criar_graficos(resultado, pasta_saida):
    """Gera gráficos gerais, por classe e de velocidade."""
    nomes_modelos = ["YOLOv8", "Faster R-CNN"]
    metricas = resultado["metricas"]

    chaves = ["precision", "recall", "map50", "map50_95"]
    rotulos = ["Precision", "Recall", "mAP50", "mAP50-95"]
    valores_yolo = [metricas["yolo"]["geral"][chave] for chave in chaves]
    valores_faster = [metricas["faster"]["geral"][chave] for chave in chaves]

    fig, ax = plt.subplots(figsize=(10, 6))
    posicoes = list(range(len(chaves)))
    largura = 0.35
    barras1 = ax.bar([p - largura / 2 for p in posicoes], valores_yolo, largura, label=nomes_modelos[0])
    barras2 = ax.bar([p + largura / 2 for p in posicoes], valores_faster, largura, label=nomes_modelos[1])
    ax.set_xticks(posicoes, rotulos)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pontuação")
    ax.set_title("Comparação geral de métricas")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(barras1, fmt="%.3f", padding=3)
    ax.bar_label(barras2, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_metricas.png"), dpi=160)
    plt.close(fig)

    classes = list(CLASS_NAMES.values())
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5))
    for ax, chave, titulo in [
        (eixos[0], "map50", "mAP50 por classe"),
        (eixos[1], "map50_95", "mAP50-95 por classe"),
    ]:
        yolo_valores = [
            metricas["yolo"]["classes"][classe][chave] or 0.0 for classe in classes
        ]
        faster_valores = [
            metricas["faster"]["classes"][classe][chave] or 0.0 for classe in classes
        ]
        posicoes = list(range(len(classes)))
        ax.bar([p - largura / 2 for p in posicoes], yolo_valores, largura, label="YOLOv8")
        ax.bar([p + largura / 2 for p in posicoes], faster_valores, largura, label="Faster R-CNN")
        ax.set_xticks(posicoes, classes)
        ax.set_ylim(0, 1)
        ax.set_title(titulo)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_classes.png"), dpi=160)
    plt.close(fig)

    velocidade = resultado["velocidade"]
    tempos = [
        velocidade["yolo"]["tempo_medio_ms"],
        velocidade["faster"]["tempo_medio_ms"],
    ]
    fps = [velocidade["yolo"]["fps"], velocidade["faster"]["fps"]]

    fig, eixos = plt.subplots(1, 2, figsize=(10, 5))
    barras = eixos[0].bar(nomes_modelos, tempos)
    eixos[0].set_title("Tempo médio por imagem")
    eixos[0].set_ylabel("Milissegundos (ms)")
    eixos[0].bar_label(barras, fmt="%.2f")
    eixos[0].grid(axis="y", alpha=0.25)

    barras = eixos[1].bar(nomes_modelos, fps)
    eixos[1].set_title("Velocidade de inferência")
    eixos[1].set_ylabel("Imagens por segundo (FPS)")
    eixos[1].bar_label(barras, fmt="%.2f")
    eixos[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_velocidade.png"), dpi=160)
    plt.close(fig)


def salvar_metricas(resultado, pasta_saida):
    """Salva os resultados em JSON e CSV."""
    with open(caminho_longo(pasta_saida / "metricas.json"), "w", encoding="utf-8") as arquivo:
        json.dump(resultado, arquivo, ensure_ascii=False, indent=4)

    caminho_csv = pasta_saida / "metricas.csv"
    with open(caminho_longo(caminho_csv), "w", newline="", encoding="utf-8-sig") as arquivo:
        escritor = csv.writer(arquivo, delimiter=";")
        escritor.writerow(["modelo", "classe", "precision", "recall", "mAP50", "mAP50-95", "instancias"])
        for modelo in ["yolo", "faster"]:
            geral = resultado["metricas"][modelo]["geral"]
            escritor.writerow([
                modelo.upper(), "Geral", geral["precision"], geral["recall"],
                geral["map50"], geral["map50_95"], geral["instances"],
            ])
            for classe, dados in resultado["metricas"][modelo]["classes"].items():
                escritor.writerow([
                    modelo.upper(), classe, dados["precision"], dados["recall"],
                    dados["map50"], dados["map50_95"], dados["instances"],
                ])
        escritor.writerow([])
        escritor.writerow(["modelo", "tempo_medio_ms", "fps"])
        for modelo in ["yolo", "faster"]:
            velocidade = resultado["velocidade"][modelo]
            escritor.writerow([modelo.upper(), velocidade["tempo_medio_ms"], velocidade["fps"]])


def criar_pasta_resultados():
    """Cria uma pasta exclusiva para a execução atual."""
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    nome = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pasta = DIR_RESULTADOS / nome
    contador = 2
    while pasta.exists():
        pasta = DIR_RESULTADOS / f"{nome}_{contador}"
        contador += 1
    pasta.mkdir(parents=True)
    return pasta


def registrar_manifesto(pasta_saida, imagens_teste, pesos_yolo, pesos_faster, quantidade_validacao):
    """Registra as informações da execução."""
    informacoes = [
        "Comparação entre YOLOv8 e Faster R-CNN",
        f"Data e hora: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Imagens de teste para comparação visual: {len(imagens_teste)}",
        f"Imagens de validação para métricas: {quantidade_validacao}",
        f"Dispositivo: {DEVICE}",
        f"Confiança para Precision/Recall: {CONF_MIN}",
        f"Confiança mínima para cálculo de AP: {AP_CONF_THRESHOLD}",
        f"Tamanho da imagem: {IMAGE_SIZE}",
        "",
        "Pesos utilizados:",
        f"YOLO: {pesos_yolo.parent.name}/{pesos_yolo.name}",
        f"Faster R-CNN: {pesos_faster.parent.name}/{pesos_faster.name}",
        "",
        "Imagens de teste processadas:",
    ]
    informacoes.extend(f"- {imagem.name}" for imagem in imagens_teste)
    with open(caminho_longo(pasta_saida / "manifest.txt"), "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(informacoes) + "\n")


def main():
    """Executa comparação visual e avaliação quantitativa."""
    if not DIR_IMAGENS.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {DIR_IMAGENS}")

    imagens_teste = sorted(
        p for p in DIR_IMAGENS.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES
    )
    if not imagens_teste:
        print("Nenhuma imagem encontrada em imagens_teste.")
        return

    yolo, faster, pesos_yolo, pesos_faster = carregar_modelos()
    pasta_saida = criar_pasta_resultados()
    pasta_visuais = pasta_saida / "comparativos_visuais"
    pasta_visuais.mkdir()

    print(f"\nComparação visual de {len(imagens_teste)} imagens...")
    for indice, caminho in enumerate(imagens_teste, start=1):
        print(f"Processando imagem {indice}/{len(imagens_teste)}: {caminho.name}")
        with Image.open(caminho) as original:
            imagem = original.convert("RGB")
        deteccoes_yolo = detectar(imagem, yolo, True, CONF_MIN)
        deteccoes_faster = detectar(imagem, faster, False, CONF_MIN)
        desenhar_comparativo(caminho, deteccoes_yolo, deteccoes_faster, pasta_visuais)

    resultado = avaliar_modelos(yolo, faster)
    resultado["configuracao"] = {
        "dispositivo": DEVICE,
        "image_size": IMAGE_SIZE,
        "confidence_threshold": CONF_MIN,
        "ap_confidence_threshold": AP_CONF_THRESHOLD,
        "iou_thresholds": IOU_THRESHOLDS,
    }

    salvar_metricas(resultado, pasta_saida)
    criar_graficos(resultado, pasta_saida)
    registrar_manifesto(
        pasta_saida, imagens_teste, pesos_yolo, pesos_faster,
        resultado["quantidade_imagens"],
    )

    print("\nComparação concluída.")
    print(f"Resultados salvos em: {pasta_saida}")
    for modelo, nome in [("yolo", "YOLOv8"), ("faster", "Faster R-CNN")]:
        geral = resultado["metricas"][modelo]["geral"]
        velocidade = resultado["velocidade"][modelo]
        print(
            f"{nome}: Precision={geral['precision']:.4f}, "
            f"Recall={geral['recall']:.4f}, mAP50={geral['map50']:.4f}, "
            f"mAP50-95={geral['map50_95']:.4f}, "
            f"Tempo={velocidade['tempo_medio_ms']:.2f} ms, "
            f"FPS={velocidade['fps']:.2f}"
        )


if __name__ == "__main__":
    main()
