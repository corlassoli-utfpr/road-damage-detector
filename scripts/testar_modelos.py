"""
Comparação visual e quantitativa entre YOLOv8n, YOLOv8s e Faster R-CNN no RDD2022.
"""

import csv
import datetime
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as F
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    p = Path(os.getenv(nome, padrao))
    return p if p.is_absolute() else ROOT / p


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

CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
AP_CONF_THRESHOLD = 0.001
EXTENSOES = {".jpg", ".jpeg", ".png", ".jfif", ".webp", ".bmp"}

# Cada modelo possui sua própria pasta de checkpoints.
MODELOS = {
    "yolo_n": {"pasta": "yolo_n", "nome": "YOLOv8n", "tipo": "yolo"},
    "yolo_s": {"pasta": "yolo", "nome": "YOLOv8s", "tipo": "yolo"},
    "faster": {"pasta": "faster", "nome": "Faster R-CNN", "tipo": "faster"},
}


def caminho_longo(caminho):
    """Retorna o caminho com prefixo estendido no Windows."""
    s = str(caminho.resolve())
    return f"\\\\?\\{s}" if os.name == "nt" and not s.startswith("\\\\?\\") else s


def localizar_checkpoint(modelo, nome_arquivo):
    """Localiza o checkpoint mais recente do modelo informado."""
    pasta_modelo = DIR_MODELS / modelo
    if not pasta_modelo.is_dir():
        raise FileNotFoundError(f"Pasta de treinamentos não encontrada: {pasta_modelo}")
    treinos = [p for p in pasta_modelo.iterdir() if p.is_dir() and (p / nome_arquivo).is_file()]
    if not treinos:
        raise FileNotFoundError(f"Nenhum checkpoint {nome_arquivo} encontrado em {pasta_modelo}")
    treino = max(treinos, key=lambda p: p.stat().st_mtime)
    print(f"Treinamento selecionado ({modelo}): {treino.name}")
    return treino / nome_arquivo


def carregar_modelos():
    """Carrega o checkpoint mais recente de cada um dos três modelos."""
    modelos, checkpoints = {}, {}

    for chave, config in MODELOS.items():
        nome_checkpoint = "yolo_model.pt" if config["tipo"] == "yolo" else "faster_model.pth"
        pesos = localizar_checkpoint(config["pasta"], nome_checkpoint)
        checkpoints[chave] = pesos

        if config["tipo"] == "yolo":
            print(f"\nCarregando {config['nome']}.")
            modelos[chave] = YOLO(str(pesos))
            continue

        print(f"\nCarregando {config['nome']}.")
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        modelo = fasterrcnn_resnet50_fpn(
            weights=None, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE,
            box_score_thresh=AP_CONF_THRESHOLD
        )
        modelo.roi_heads.box_predictor = FastRCNNPredictor(
            modelo.roi_heads.box_predictor.cls_score.in_features, 5
        )
        checkpoint = torch.load(pesos, map_location=DEVICE, weights_only=False)
        estado_modelo = checkpoint
        if isinstance(checkpoint, dict):
            estado_modelo = checkpoint.get("model_state_dict", checkpoint)
        modelo.load_state_dict(estado_modelo)
        modelos[chave] = modelo.to(DEVICE).eval()

    return modelos, checkpoints

def sincronizar_gpu():
    """Sincroniza a GPU para medição precisa do tempo de inferência."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def detectar(imagem, modelo, eh_yolo, confianca=CONF_MIN):
    """Executa inferência e retorna lista de {box, class_id, score}."""
    dets = []
    if eh_yolo:
        for res in modelo.predict(imagem, imgsz=IMAGE_SIZE, conf=confianca, max_det=100, device=DEVICE, verbose=False):
            for c in res.boxes:
                dets.append({
                    "box": c.xyxy[0].detach().cpu().tolist(),
                    "class_id": int(c.cls[0]),
                    "score": float(c.conf[0]),
                })
    else:
        with torch.no_grad():
            res = modelo([F.to_tensor(imagem).to(DEVICE)])[0]
        for box, score, cls in zip(res["boxes"], res["scores"], res["labels"]):
            s = float(score.item())
            if s >= confianca:
                dets.append({"box": box.detach().cpu().tolist(), "class_id": int(cls.item()) - 1, "score": s})

    return [d for d in dets if 0 <= d["class_id"] < len(CLASS_NAMES)]


def carregar_anotacoes(caminho_label, largura, altura):
    """Lê anotações no formato YOLO e converte para coordenadas xyxy."""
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
        if not classe.is_integer() or int(classe) not in CLASS_NAMES or w <= 0 or h <= 0:
            continue
        x1, y1 = max(0.0, (cx - w / 2) * largura), max(0.0, (cy - h / 2) * altura)
        x2, y2 = min(float(largura), (cx + w / 2) * largura), min(float(altura), (cy + h / 2) * altura)
        if x2 > x1 and y2 > y1:
            caixas[int(classe)].append([x1, y1, x2, y2])
    return caixas


def calcular_iou(a, b):
    """Calcula a interseção sobre união (IoU) entre duas caixas xyxy."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    uniao = area_a + area_b - inter
    return inter / uniao if uniao > 0 else 0.0


def avaliar_correspondencias(predicoes, anotacoes, classe, limiar_iou, confianca=None):
    """Associa previsões às anotações reais por IoU sem duplicidades."""
    total_gt = sum(len(item.get(classe, [])) for item in anotacoes)
    candidatos = [
        (d["score"], idx, d["box"])
        for idx, dets in enumerate(predicoes)
        for d in dets
        if d["class_id"] == classe and (confianca is None or d["score"] >= confianca)
    ]
    candidatos.sort(key=lambda item: item[0], reverse=True)

    encontrados = [set() for _ in anotacoes]
    tp, fp = [], []
    for _, idx, caixa in candidatos:
        reais = anotacoes[idx].get(classe, [])
        melhor_iou, melhor_gt = 0.0, None
        for gt_idx, real in enumerate(reais):
            if gt_idx not in encontrados[idx]:
                iou = calcular_iou(caixa, real)
                if iou > melhor_iou:
                    melhor_iou, melhor_gt = iou, gt_idx
        if melhor_gt is not None and melhor_iou >= limiar_iou:
            encontrados[idx].add(melhor_gt)
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    return tp, fp, total_gt


def calcular_ap(tp, fp, total_gt):
    """Calcula a Average Precision (AP) interpolada em 101 pontos."""
    if total_gt == 0:
        return None
    if not tp:
        return 0.0

    recalls, precisions = [0.0], [1.0]
    tp_acum = fp_acum = 0
    for t, f in zip(tp, fp):
        tp_acum += t
        fp_acum += f
        recalls.append(tp_acum / total_gt)
        precisions.append(tp_acum / (tp_acum + fp_acum))
    recalls.append(1.0)
    precisions.append(0.0)

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    pontos = [i / 100 for i in range(101)]
    area = 0.0
    for r_alvo in pontos:
        vals = [p for r, p in zip(recalls, precisions) if r >= r_alvo]
        if vals:
            area += max(vals)
    return area / len(pontos)


def calcular_metricas(predicoes, anotacoes):
    """Calcula Precision, Recall, mAP50 e mAP50-95 por classe e geral."""
    por_classe = {}
    ap_por_limiar = {lim: [] for lim in IOU_THRESHOLDS}
    total_tp = total_fp = total_gt = 0

    for classe, nome in CLASS_NAMES.items():
        tp50, fp50, gt = avaliar_correspondencias(predicoes, anotacoes, classe, 0.50, CONF_MIN)
        tp_c, fp_c = sum(tp50), sum(fp50)
        total_tp += tp_c; total_fp += fp_c; total_gt += gt

        aps = []
        for lim in IOU_THRESHOLDS:
            tp, fp, q_gt = avaliar_correspondencias(predicoes, anotacoes, classe, lim)
            ap = calcular_ap(tp, fp, q_gt)
            if ap is not None:
                aps.append(ap)
                ap_por_limiar[lim].append(ap)

        por_classe[nome] = {
            "precision": tp_c / (tp_c + fp_c) if tp_c + fp_c else 0.0,
            "recall": tp_c / gt if gt else 0.0,
            "map50": aps[0] if aps else None,
            "map50_95": sum(aps) / len(aps) if aps else None,
            "instances": gt,
        }

    todos_aps = [v for vals in ap_por_limiar.values() for v in vals]
    geral = {
        "precision": total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0,
        "recall": total_tp / total_gt if total_gt else 0.0,
        "map50": sum(ap_por_limiar[0.5]) / len(ap_por_limiar[0.5]) if ap_por_limiar[0.5] else 0.0,
        "map50_95": sum(todos_aps) / len(todos_aps) if todos_aps else 0.0,
        "instances": total_gt,
    }
    return {"geral": geral, "classes": por_classe}


def medir_inferencia(caminhos, modelo, eh_yolo):
    """Mede o tempo médio de inferência (ms) e a taxa em FPS."""
    tempos = []
    for caminho in caminhos:
        with Image.open(caminho) as orig:
            img = orig.convert("RGB")
        sincronizar_gpu()
        t0 = time.perf_counter()
        detectar(img, modelo, eh_yolo, AP_CONF_THRESHOLD)
        sincronizar_gpu()
        tempos.append(time.perf_counter() - t0)
    total = sum(tempos)
    return {
        "tempo_medio_ms": (total / len(tempos)) * 1000 if tempos else 0.0,
        "fps": len(tempos) / total if total > 0 else 0.0,
    }



def avaliar_modelos(modelos):
    """Avalia os três modelos no mesmo conjunto de validação."""
    pasta_imgs = DIR_DATASET / "val" / "images"
    pasta_lbls = DIR_DATASET / "val" / "labels"
    if not pasta_imgs.is_dir() or not pasta_lbls.is_dir():
        raise FileNotFoundError("A avaliação exige dataset_rdd/val/images e dataset_rdd/val/labels.")

    caminhos = sorted(p for p in pasta_imgs.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES)
    if not caminhos:
        raise ValueError(f"Nenhuma imagem encontrada em {pasta_imgs}")

    predicoes = {chave: [] for chave in modelos}
    anotacoes = []

    print(f"\nAvaliação quantitativa: {len(caminhos)} imagens de validação.")
    for i, caminho in enumerate(caminhos, 1):
        print(f"\\rValidando {i}/{len(caminhos)}: {caminho.name}", end="", flush=True)
        with Image.open(caminho) as original:
            imagem = original.convert("RGB")

        anotacoes.append(carregar_anotacoes(pasta_lbls / f"{caminho.stem}.txt", *imagem.size))
        for chave, modelo in modelos.items():
            eh_yolo = MODELOS[chave]["tipo"] == "yolo"
            predicoes[chave].append(detectar(imagem, modelo, eh_yolo, AP_CONF_THRESHOLD))

    print("\nCalculando métricas...")
    metricas = {chave: calcular_metricas(pred, anotacoes) for chave, pred in predicoes.items()}

    print("Medindo velocidade de inferência...")
    velocidade = {}
    for chave, modelo in modelos.items():
        eh_yolo = MODELOS[chave]["tipo"] == "yolo"
        velocidade[chave] = medir_inferencia(caminhos, modelo, eh_yolo)

    return {"quantidade_imagens": len(caminhos), "metricas": metricas, "velocidade": velocidade}


def desenhar_comparativo(caminho, deteccoes, pasta_saida):
    """Gera uma imagem com as detecções dos três modelos lado a lado."""
    with Image.open(caminho) as original:
        imagem = original.convert("RGB")

    largura, altura = imagem.size
    canvas = Image.new("RGB", (largura * len(MODELOS), altura), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    try:
        fonte = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        fonte = ImageFont.load_default()

    cores = {"yolo_n": "red", "yolo_s": "green", "faster": "blue"}

    for indice, (chave, config) in enumerate(MODELOS.items()):
        deslocamento = indice * largura
        canvas.paste(imagem, (deslocamento, 0))
        cor = cores[chave]

        for deteccao in deteccoes[chave]:
            x1, y1, x2, y2 = deteccao["box"]
            caixa = [x1 + deslocamento, y1, x2 + deslocamento, y2]
            draw.rectangle(caixa, outline=cor, width=2)

            texto = f"{CLASS_NAMES[deteccao['class_id']]} {deteccao['score']:.2f}"
            limites = draw.textbbox((0, 0), texto, font=fonte)
            altura_texto = limites[3] - limites[1]
            largura_texto = limites[2] - limites[0]
            draw.rectangle(
                [caixa[0], caixa[1] - altura_texto - 4,
                 caixa[0] + largura_texto + 4, caixa[1]],
                fill=cor
            )
            draw.text(
                (caixa[0] + 2, caixa[1] - altura_texto - 2),
                texto, fill="white", font=fonte
            )

        draw.text((deslocamento + 10, 10), config["nome"], fill=cor, font=fonte)

    canvas.save(caminho_longo(pasta_saida / f"comparativo_{caminho.stem}.jpg"), quality=90)


def _plot_comparativo(ax, rotulos, valores, titulo, ylabel=None, rotular=False):
    """Plota barras para todos os modelos mantendo a mesma escala."""
    quantidade = len(MODELOS)
    largura = 0.8 / quantidade
    posicoes = list(range(len(rotulos)))

    for indice, (chave, config) in enumerate(MODELOS.items()):
        deslocamento = (indice - (quantidade - 1) / 2) * largura
        barras = ax.bar(
            [pos + deslocamento for pos in posicoes],
            valores[chave], largura, label=config["nome"]
        )
        if rotular:
            ax.bar_label(barras, fmt="%.3f", padding=2, fontsize=8)

    ax.set_xticks(posicoes, rotulos)
    ax.set_ylim(0, 1)
    ax.set_title(titulo)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def criar_graficos(resultado, pasta_saida):
    """Gera gráficos comparativos de métricas, classes e velocidade."""
    metricas = resultado["metricas"]
    velocidade = resultado["velocidade"]
    chaves = ["precision", "recall", "map50", "map50_95"]
    rotulos = ["Precision", "Recall", "mAP50", "mAP50-95"]

    fig, ax = plt.subplots(figsize=(11, 6))
    valores = {chave: [metricas[chave]["geral"][m] for m in chaves] for chave in MODELOS}
    _plot_comparativo(ax, rotulos, valores, "Comparação geral de métricas", "Pontuação", True)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_metricas.png"), dpi=160)
    plt.close(fig)

    classes = list(CLASS_NAMES.values())
    fig, eixos = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metrica, titulo in [
        (eixos[0], "map50", "mAP50 por classe"),
        (eixos[1], "map50_95", "mAP50-95 por classe"),
    ]:
        valores = {
            chave: [metricas[chave]["classes"][classe][metrica] or 0.0 for classe in classes]
            for chave in MODELOS
        }
        _plot_comparativo(ax, classes, valores, titulo)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_classes.png"), dpi=160)
    plt.close(fig)

    fig, eixos = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metrica, titulo, rotulo in [
        (eixos[0], "tempo_medio_ms", "Tempo médio por imagem", "Milissegundos (ms)"),
        (eixos[1], "fps", "Velocidade de inferência", "Imagens por segundo (FPS)"),
    ]:
        barras = ax.bar(
            [MODELOS[chave]["nome"] for chave in MODELOS],
            [velocidade[chave][metrica] for chave in MODELOS]
        )
        ax.set_title(titulo)
        ax.set_ylabel(rotulo)
        ax.bar_label(barras, fmt="%.2f")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_velocidade.png"), dpi=160)
    plt.close(fig)


def salvar_metricas(resultado, pasta_saida):
    """Salva métricas gerais e por classe em JSON e CSV."""
    with open(caminho_longo(pasta_saida / "metricas.json"), "w", encoding="utf-8") as arquivo:
        json.dump(resultado, arquivo, ensure_ascii=False, indent=4)

    with open(caminho_longo(pasta_saida / "metricas.csv"), "w", newline="", encoding="utf-8-sig") as arquivo:
        escritor = csv.writer(arquivo, delimiter=";")
        escritor.writerow(["modelo", "classe", "precision", "recall", "mAP50", "mAP50-95", "instancias"])

        for chave, config in MODELOS.items():
            geral = resultado["metricas"][chave]["geral"]
            escritor.writerow([
                config["nome"], "Geral", geral["precision"], geral["recall"],
                geral["map50"], geral["map50_95"], geral["instances"]
            ])
            for classe, dados in resultado["metricas"][chave]["classes"].items():
                escritor.writerow([
                    config["nome"], classe, dados["precision"], dados["recall"],
                    dados["map50"], dados["map50_95"], dados["instances"]
                ])

        escritor.writerow([])
        escritor.writerow(["modelo", "tempo_medio_ms", "fps"])
        for chave, config in MODELOS.items():
            dados = resultado["velocidade"][chave]
            escritor.writerow([config["nome"], dados["tempo_medio_ms"], dados["fps"]])

def criar_pasta_resultados():
    """Cria uma pasta exclusiva com data e hora para os resultados."""
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    nome = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pasta, c = DIR_RESULTADOS / nome, 2
    while pasta.exists():
        pasta = DIR_RESULTADOS / f"{nome}_{c}"
        c += 1
    pasta.mkdir(parents=True)
    return pasta



def registrar_manifesto(pasta_saida, imagens_teste, checkpoints, quantidade_validacao):
    """Registra os checkpoints e as configurações da comparação."""
    linhas = [
        "Comparação entre YOLOv8n, YOLOv8s e Faster R-CNN",
        f"Data e hora: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Imagens para comparação visual: {len(imagens_teste)}",
        f"Imagens de validação: {quantidade_validacao}",
        f"Dispositivo: {DEVICE}",
        f"Confiança para Precision/Recall: {CONF_MIN}",
        f"Confiança mínima para cálculo de AP: {AP_CONF_THRESHOLD}",
        f"Tamanho da imagem: {IMAGE_SIZE}",
        "",
        "Pesos utilizados:",
    ]

    for chave, config in MODELOS.items():
        caminho = checkpoints[chave]
        linhas.append(f"{config['nome']}: {caminho.parent.name}/{caminho.name}")

    linhas.extend(["", "Imagens processadas:", *(f"- {imagem.name}" for imagem in imagens_teste)])
    (pasta_saida / "manifest.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    """Executa a comparação visual e quantitativa dos três modelos."""
    if not DIR_IMAGENS.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {DIR_IMAGENS}")

    imagens_teste = sorted(
        caminho for caminho in DIR_IMAGENS.iterdir()
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES
    )
    if not imagens_teste:
        print("Nenhuma imagem encontrada em imagens_teste.")
        return

    modelos, checkpoints = carregar_modelos()
    pasta_saida = criar_pasta_resultados()
    pasta_visuais = pasta_saida / "comparativos_visuais"
    pasta_visuais.mkdir()

    print(f"\nComparação visual de {len(imagens_teste)} imagens...")
    for indice, caminho in enumerate(imagens_teste, 1):
        print(f"Processando imagem {indice}/{len(imagens_teste)}: {caminho.name}")
        with Image.open(caminho) as original:
            imagem = original.convert("RGB")

        deteccoes = {}
        for chave, modelo in modelos.items():
            eh_yolo = MODELOS[chave]["tipo"] == "yolo"
            deteccoes[chave] = detectar(imagem, modelo, eh_yolo, CONF_MIN)

        desenhar_comparativo(caminho, deteccoes, pasta_visuais)

    resultado = avaliar_modelos(modelos)
    resultado["configuracao"] = {
        "dispositivo": DEVICE,
        "image_size": IMAGE_SIZE,
        "confidence_threshold": CONF_MIN,
        "ap_confidence_threshold": AP_CONF_THRESHOLD,
        "iou_thresholds": IOU_THRESHOLDS,
    }

    salvar_metricas(resultado, pasta_saida)
    criar_graficos(resultado, pasta_saida)
    registrar_manifesto(pasta_saida, imagens_teste, checkpoints, resultado["quantidade_imagens"])

    print(f"\nComparação concluída. Resultados salvos em: {pasta_saida}")
    for chave, config in MODELOS.items():
        geral = resultado["metricas"][chave]["geral"]
        tempo = resultado["velocidade"][chave]
        print(
            f"{config['nome']}: Precision={geral['precision']:.4f}, "
            f"Recall={geral['recall']:.4f}, mAP50={geral['map50']:.4f}, "
            f"mAP50-95={geral['map50_95']:.4f}, "
            f"Tempo={tempo['tempo_medio_ms']:.2f} ms, FPS={tempo['fps']:.2f}"
        )


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()
