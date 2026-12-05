"""
Comparação visual entre YOLOv8 e Faster R-CNN.
Carrega os pesos do treinamento mais recente de cada modelo.
Cada execução gera uma pasta própria com todos os comparativos.
"""

import os
import datetime
from pathlib import Path

import torch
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


# Configurações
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
    1: "D00 - Long",
    2: "D10 - Trans",
    3: "D20 - Jacare",
    4: "D40 - Buraco",
}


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
        raise FileNotFoundError(
            f"Pasta de treinamentos não encontrada: {pasta_modelo}"
        )

    treinamentos = [
        pasta for pasta in pasta_modelo.iterdir()
        if pasta.is_dir() and (pasta / nome_arquivo).is_file()
    ]

    if not treinamentos:
        raise FileNotFoundError(
            f"Nenhum checkpoint {nome_arquivo} encontrado em {pasta_modelo}"
        )

    # Seleciona a pasta de treinamento modificada mais recentemente.
    treinamento = max(
        treinamentos,
        key=lambda pasta: pasta.stat().st_mtime,
    )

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
    )

    faster.roi_heads.box_predictor = FastRCNNPredictor(
        faster.roi_heads.box_predictor.cls_score.in_features,
        5,
    )

    estado = torch.load(
        pesos_faster,
        map_location=DEVICE,
        weights_only=False,
    )

    faster.load_state_dict(estado)
    faster.to(DEVICE)
    faster.eval()

    return yolo, faster, pesos_yolo, pesos_faster


def detectar(imagem, modelo, eh_yolo):
    """Realiza as detecções em uma imagem."""
    deteccoes = []

    if eh_yolo:
        resultados = modelo.predict(
            imagem,
            conf=CONF_MIN,
            device=DEVICE,
            verbose=False,
        )

        for resultado in resultados:
            for caixa in resultado.boxes:
                classe = int(caixa.cls[0]) + 1

                deteccoes.append({
                    "box": caixa.xyxy[0].tolist(),
                    "label": CLASS_NAMES.get(classe, f"C{classe}"),
                    "score": float(caixa.conf[0]),
                })

    else:
        imagem_tensor = F.to_tensor(imagem).to(DEVICE)

        with torch.no_grad():
            resultado = modelo([imagem_tensor])[0]

        for caixa, confianca, classe in zip(
            resultado["boxes"],
            resultado["scores"],
            resultado["labels"],
        ):
            if confianca.item() >= CONF_MIN:
                classe = int(classe)

                deteccoes.append({
                    "box": caixa.cpu().tolist(),
                    "label": CLASS_NAMES.get(classe, f"C{classe}"),
                    "score": float(confianca),
                })

    return deteccoes


def desenhar_comparativo(
    caminho,
    deteccoes_yolo,
    deteccoes_faster,
    pasta_saida,
):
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

            caixa = [
                x1 + deslocamento,
                y1,
                x2 + deslocamento,
                y2,
            ]

            desenho.rectangle(caixa, outline=cor, width=2)

            texto = f"{deteccao['label']} {deteccao['score']:.2f}"
            medidas = desenho.textbbox((0, 0), texto, font=fonte)

            altura_texto = medidas[3] - medidas[1]
            largura_texto = medidas[2] - medidas[0]

            desenho.rectangle(
                [
                    caixa[0],
                    caixa[1] - altura_texto - 4,
                    caixa[0] + largura_texto + 4,
                    caixa[1],
                ],
                fill=cor,
            )

            desenho.text(
                (caixa[0] + 2, caixa[1] - altura_texto - 2),
                texto,
                fill="white",
                font=fonte,
            )

    desenhar_caixas(deteccoes_yolo, 0, "red")
    desenhar_caixas(deteccoes_faster, largura, "blue")

    desenho.text((10, 10), "YOLOv8", fill="red", font=fonte)
    desenho.text(
        (largura + 10, 10),
        "Faster R-CNN",
        fill="blue",
        font=fonte,
    )

    # Inclui a extensão original no nome para evitar sobrescritas.
    destino = pasta_saida / f"comparativo_{caminho.stem}_{caminho.suffix[1:]}.jpg"

    canvas.save(caminho_longo(destino), quality=90)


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


def registrar_manifesto(
    pasta_saida,
    imagens,
    pesos_yolo,
    pesos_faster,
):
    """Registra informações da execução dos testes."""
    manifesto = pasta_saida / "manifest.txt"

    data = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    informacoes = [
        "Comparação entre YOLOv8 e Faster R-CNN",
        f"Data e hora: {data}",
        f"Quantidade de imagens: {len(imagens)}",
        f"Dispositivo: {DEVICE}",
        f"Confiança mínima: {CONF_MIN}",
        f"Tamanho da imagem: {IMAGE_SIZE}",
        "",
        "Pesos utilizados:",
        f"YOLO: {pesos_yolo.parent.name}/{pesos_yolo.name}",
        f"Faster R-CNN: {pesos_faster.parent.name}/{pesos_faster.name}",
        "",
        "Imagens processadas:",
    ]

    for imagem in imagens:
        informacoes.append(f"- {imagem.name}")

    with open(caminho_longo(manifesto), "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(informacoes) + "\n")


def main():
    """Executa a comparação entre os modelos."""
    if not DIR_IMAGENS.is_dir():
        raise FileNotFoundError(
            f"Diretório de imagens não encontrado: {DIR_IMAGENS}"
        )

    extensoes = {".jpg", ".jpeg", ".png", ".jfif", ".webp"}

    # Seleciona todas as imagens disponíveis.
    imagens = sorted(
        p for p in DIR_IMAGENS.iterdir()
        if p.is_file() and p.suffix.lower() in extensoes
    )

    if not imagens:
        print("Nenhuma imagem encontrada.")
        return

    print(f"Total de imagens encontradas: {len(imagens)}")

    yolo, faster, pesos_yolo, pesos_faster = carregar_modelos()

    pasta_saida = criar_pasta_resultados()

    print(f"\nProcessando {len(imagens)} imagens...")
    print(f"Resultados desta execução: {pasta_saida}\n")

    for indice, caminho in enumerate(imagens, start=1):
        print(
            f"Processando imagem {indice}/{len(imagens)}: "
            f"{caminho.name}"
        )

        with Image.open(caminho) as imagem:
            imagem = imagem.convert("RGB")

        deteccoes_yolo = detectar(imagem, yolo, True)
        deteccoes_faster = detectar(imagem, faster, False)

        desenhar_comparativo(
            caminho,
            deteccoes_yolo,
            deteccoes_faster,
            pasta_saida,
        )

    registrar_manifesto(
        pasta_saida,
        imagens,
        pesos_yolo,
        pesos_faster,
    )

    print("\nComparação concluída.")
    print(f"Total de imagens processadas: {len(imagens)}")
    print(f"Resultados salvos em: {pasta_saida}")


if __name__ == "__main__":
    main()
