"""
Comparação visual e quantitativa entre YOLOv8 e Faster R-CNN no RDD2022.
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
    """Carrega os pesos mais recentes de YOLOv8 e Faster R-CNN."""
    pesos_yolo = localizar_checkpoint("yolo", "yolo_model.pt")
    pesos_faster = localizar_checkpoint("faster", "faster_model.pth")

    print(f"\nCarregando YOLO: {pesos_yolo.name}")
    yolo = YOLO(str(pesos_yolo))

    print("Carregando Faster R-CNN.")
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    faster = fasterrcnn_resnet50_fpn(
        weights=None, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE, box_score_thresh=AP_CONF_THRESHOLD
    )
    faster.roi_heads.box_predictor = FastRCNNPredictor(faster.roi_heads.box_predictor.cls_score.in_features, 5)
    faster.load_state_dict(torch.load(pesos_faster, map_location=DEVICE, weights_only=False))
    faster.to(DEVICE).eval()
    return yolo, faster, pesos_yolo, pesos_faster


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


def avaliar_modelos(yolo, faster):
    """Avalia quantitativamente os dois modelos no conjunto de validação."""
    pasta_imgs, pasta_lbls = DIR_DATASET / "val" / "images", DIR_DATASET / "val" / "labels"
    if not pasta_imgs.is_dir() or not pasta_lbls.is_dir():
        raise FileNotFoundError("A avaliação exige dataset_rdd/val/images e dataset_rdd/val/labels.")
    caminhos = sorted(p for p in pasta_imgs.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES)
    if not caminhos:
        raise ValueError(f"Nenhuma imagem encontrada em {pasta_imgs}")

    print(f"\nAvaliação quantitativa: {len(caminhos)} imagens de validação.")
    pred_yolo, pred_faster, anotacoes = [], [], []
    for i, cam in enumerate(caminhos, 1):
        print(f"\rValidando {i}/{len(caminhos)}: {cam.name}", end="", flush=True)
        with Image.open(cam) as orig:
            img = orig.convert("RGB")
        anotacoes.append(carregar_anotacoes(pasta_lbls / f"{cam.stem}.txt", *img.size))
        pred_yolo.append(detectar(img, yolo, True, AP_CONF_THRESHOLD))
        pred_faster.append(detectar(img, faster, False, AP_CONF_THRESHOLD))

    print("\nCalculando métricas...")
    m_yolo, m_faster = calcular_metricas(pred_yolo, anotacoes), calcular_metricas(pred_faster, anotacoes)
    print("Medindo velocidade de inferência...")
    return {
        "quantidade_imagens": len(caminhos),
        "metricas": {"yolo": m_yolo, "faster": m_faster},
        "velocidade": {"yolo": medir_inferencia(caminhos, yolo, True), "faster": medir_inferencia(caminhos, faster, False)},
    }


def desenhar_comparativo(caminho, det_yolo, det_faster, pasta_saida):
    """Gera imagem lado a lado com detecções de YOLOv8 e Faster R-CNN."""
    with Image.open(caminho) as orig:
        img = orig.convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w * 2, h), (255, 255, 255))
    canvas.paste(img, (0, 0)); canvas.paste(img, (w, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for dets, offset, cor, titulo in [(det_yolo, 0, "red", "YOLOv8"), (det_faster, w, "blue", "Faster R-CNN")]:
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            box = [x1 + offset, y1, x2 + offset, y2]
            draw.rectangle(box, outline=cor, width=2)
            txt = f"{CLASS_NAMES[d['class_id']]} {d['score']:.2f}"
            bb = draw.textbbox((0, 0), txt, font=font)
            draw.rectangle([box[0], box[1] - (bb[3] - bb[1]) - 4, box[0] + (bb[2] - bb[0]) + 4, box[1]], fill=cor)
            draw.text((box[0] + 2, box[1] - (bb[3] - bb[1]) - 2), txt, fill="white", font=font)
        draw.text((offset + 10, 10), titulo, fill=cor, font=font)

    canvas.save(caminho_longo(pasta_saida / f"comparativo_{caminho.stem}.jpg"), quality=90)


def _plot_duplo(ax, rotulos, v1, v2, titulo, ylabel=None, rotular=False):
    """Plota barras comparativas entre YOLOv8 e Faster R-CNN."""
    pos, larg = list(range(len(rotulos))), 0.35
    b1 = ax.bar([p - larg / 2 for p in pos], v1, larg, label="YOLOv8")
    b2 = ax.bar([p + larg / 2 for p in pos], v2, larg, label="Faster R-CNN")
    ax.set_xticks(pos, rotulos)
    ax.set_ylim(0, 1)
    ax.set_title(titulo)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    if rotular:
        ax.bar_label(b1, fmt="%.3f", padding=3)
        ax.bar_label(b2, fmt="%.3f", padding=3)


def criar_graficos(resultado, pasta_saida):
    """Gera gráficos de métricas gerais, por classe e velocidade."""
    m, vel = resultado["metricas"], resultado["velocidade"]
    chaves = ["precision", "recall", "map50", "map50_95"]
    rotulos = ["Precision", "Recall", "mAP50", "mAP50-95"]

    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_duplo(ax, rotulos, [m["yolo"]["geral"][c] for c in chaves], [m["faster"]["geral"][c] for c in chaves],
                "Comparação geral de métricas", "Pontuação", rotular=True)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_metricas.png"), dpi=160)
    plt.close(fig)

    classes = list(CLASS_NAMES.values())
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5))
    for ax, ch, tit in [(eixos[0], "map50", "mAP50 por classe"), (eixos[1], "map50_95", "mAP50-95 por classe")]:
        _plot_duplo(ax, classes, [m["yolo"]["classes"][c][ch] or 0.0 for c in classes],
                    [m["faster"]["classes"][c][ch] or 0.0 for c in classes], tit)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_classes.png"), dpi=160)
    plt.close(fig)

    fig, eixos = plt.subplots(1, 2, figsize=(10, 5))
    for ax, chave, tit, ylab in [
        (eixos[0], "tempo_medio_ms", "Tempo médio por imagem", "Milissegundos (ms)"),
        (eixos[1], "fps", "Velocidade de inferência", "Imagens por segundo (FPS)"),
    ]:
        b = ax.bar(["YOLOv8", "Faster R-CNN"], [vel["yolo"][chave], vel["faster"][chave]])
        ax.set_title(tit); ax.set_ylabel(ylab); ax.bar_label(b, fmt="%.2f"); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho_longo(pasta_saida / "comparacao_velocidade.png"), dpi=160)
    plt.close(fig)


def salvar_metricas(resultado, pasta_saida):
    """Exporta métricas e velocidade para arquivos JSON e CSV."""
    with open(caminho_longo(pasta_saida / "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=4)

    with open(caminho_longo(pasta_saida / "metricas.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["modelo", "classe", "precision", "recall", "mAP50", "mAP50-95", "instancias"])
        for mod in ("yolo", "faster"):
            g = resultado["metricas"][mod]["geral"]
            w.writerow([mod.upper(), "Geral", g["precision"], g["recall"], g["map50"], g["map50_95"], g["instances"]])
            for cls, d in resultado["metricas"][mod]["classes"].items():
                w.writerow([mod.upper(), cls, d["precision"], d["recall"], d["map50"], d["map50_95"], d["instances"]])
        w.writerow([])
        w.writerow(["modelo", "tempo_medio_ms", "fps"])
        for mod in ("yolo", "faster"):
            v = resultado["velocidade"][mod]
            w.writerow([mod.upper(), v["tempo_medio_ms"], v["fps"]])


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


def registrar_manifesto(pasta_saida, imagens_teste, pesos_yolo, pesos_faster, qtd_val):
    """Registra as configurações e arquivos utilizados no manifest.txt."""
    linhas = [
        "Comparação entre YOLOv8 e Faster R-CNN",
        f"Data e hora: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Imagens de teste para comparação visual: {len(imagens_teste)}",
        f"Imagens de validação para métricas: {qtd_val}",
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
        *(f"- {img.name}" for img in imagens_teste),
    ]
    with open(caminho_longo(pasta_saida / "manifest.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def main():
    """Executa a comparação visual e a avaliação quantitativa completa."""
    if not DIR_IMAGENS.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {DIR_IMAGENS}")
    imagens_teste = sorted(p for p in DIR_IMAGENS.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES)
    if not imagens_teste:
        print("Nenhuma imagem encontrada em imagens_teste.")
        return

    yolo, faster, pesos_yolo, pesos_faster = carregar_modelos()
    pasta_saida = criar_pasta_resultados()
    pasta_visuais = pasta_saida / "comparativos_visuais"
    pasta_visuais.mkdir()

    print(f"\nComparação visual de {len(imagens_teste)} imagens...")
    for i, cam in enumerate(imagens_teste, 1):
        print(f"Processando imagem {i}/{len(imagens_teste)}: {cam.name}")
        with Image.open(cam) as orig:
            img = orig.convert("RGB")
        desenhar_comparativo(cam, detectar(img, yolo, True, CONF_MIN), detectar(img, faster, False, CONF_MIN), pasta_visuais)

    resultado = avaliar_modelos(yolo, faster)
    resultado["configuracao"] = {
        "dispositivo": DEVICE, "image_size": IMAGE_SIZE, "confidence_threshold": CONF_MIN,
        "ap_confidence_threshold": AP_CONF_THRESHOLD, "iou_thresholds": IOU_THRESHOLDS,
    }
    salvar_metricas(resultado, pasta_saida)
    criar_graficos(resultado, pasta_saida)
    registrar_manifesto(pasta_saida, imagens_teste, pesos_yolo, pesos_faster, resultado["quantidade_imagens"])

    print(f"\nComparação concluída.\nResultados salvos em: {pasta_saida}")
    for mod, nome in [("yolo", "YOLOv8"), ("faster", "Faster R-CNN")]:
        g, v = resultado["metricas"][mod]["geral"], resultado["velocidade"][mod]
        print(f"{nome}: Precision={g['precision']:.4f}, Recall={g['recall']:.4f}, "
              f"mAP50={g['map50']:.4f}, mAP50-95={g['map50_95']:.4f}, "
              f"Tempo={v['tempo_medio_ms']:.2f} ms, FPS={v['fps']:.2f}")


if __name__ == "__main__":
    main()
