"""
Treinamento de YOLOv8 e Faster R-CNN com o dataset RDD2022.
Cada treinamento possui sua própria pasta com um único arquivo de pesos
e seu respectivo manifesto.
Os checkpoints são salvos ao final de cada época.
"""

import os
import argparse
import datetime
import random
import shutil
import subprocess
import time
from pathlib import Path

import torch
import yaml
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    caminho = Path(os.getenv(nome, padrao))
    return caminho if caminho.is_absolute() else ROOT / caminho


# Configurações do projeto
DIR_DATASET = caminho_env("DATASET_DIR", "./dataset_rdd")
DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")
DIR_CONFIG = ROOT / "config" / "data.yaml"
DIR_TEMP = ROOT / ".treino_temp"

# Argumentos: os valores padrão vêm do .env
parser = argparse.ArgumentParser(description="Treinamento YOLOv8 e Faster R-CNN")

parser.add_argument("target", nargs="?", choices=["yolo", "faster"], default="yolo")
parser.add_argument("epochs", nargs="?", type=int, default=int(os.getenv("EPOCHS", 10)))
parser.add_argument("batch", nargs="?", type=int, default=int(os.getenv("BATCH_SIZE", 8)))
parser.add_argument("limit", nargs="?", type=int, default=3000)

parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=os.getenv("DEVICE", "auto").lower())
parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMAGE_SIZE", 640)))
parser.add_argument("--workers", type=int, default=int(os.getenv("NUM_WORKERS", 2)))
parser.add_argument("--gpu-frac", type=float, default=float(os.getenv("GPU_MEMORY_LIMIT", 0.85)))
parser.add_argument("--temp-limit", type=float, default=float(os.getenv("GPU_TEMP_LIMIT", 76)))
parser.add_argument("--novo", action="store_true", help="Inicia um novo treinamento")

args = parser.parse_args()

# Define o dispositivo de execução
if args.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(args.device)

if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA foi solicitada, mas não está disponível.")

if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)

print(f"Dispositivo selecionado: {device}")


def validar_dados():
    """Verifica se o dataset e o arquivo de configuração existem."""
    if not DIR_CONFIG.is_file():
        raise FileNotFoundError(f"Configuração não encontrada: {DIR_CONFIG}")

    pastas = [
        DIR_DATASET / "train" / "images",
        DIR_DATASET / "train" / "labels",
        DIR_DATASET / "val" / "images",
    ]

    for pasta in pastas:
        if not pasta.is_dir():
            raise FileNotFoundError(f"Diretório não encontrado: {pasta}")

    # Ajusta o caminho do dataset conforme o .env
    with open(DIR_CONFIG, "r", encoding="utf-8") as arquivo:
        config = yaml.safe_load(arquivo)

    config["path"] = str(DIR_DATASET.resolve())

    DIR_TEMP.mkdir(parents=True, exist_ok=True)
    yaml_temp = DIR_TEMP / "data.yaml"

    with open(yaml_temp, "w", encoding="utf-8") as arquivo:
        yaml.safe_dump(config, arquivo, sort_keys=False)

    return yaml_temp


def criar_pasta_treinamento(modelo, checkpoint_nome):
    """Cria uma pasta para um novo treino ou localiza um treino anterior."""
    pasta_modelo = DIR_MODELS / modelo
    pasta_modelo.mkdir(parents=True, exist_ok=True)

    # Procura um treinamento anterior com checkpoint.
    if not args.novo:
        treinamentos = sorted(
            [p for p in pasta_modelo.iterdir() if p.is_dir()],
            reverse=True,
        )

        for pasta in treinamentos:
            if (pasta / checkpoint_nome).is_file():
                print(f"Treinamento anterior encontrado: {pasta.name}")
                return pasta

    # Cria uma pasta nova com data e hora.
    nome = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pasta = pasta_modelo / nome

    contador = 2
    while pasta.exists():
        pasta = pasta_modelo / f"{nome}_{contador}"
        contador += 1

    pasta.mkdir(parents=True)

    print(f"Nova pasta de treinamento: {pasta}")

    return pasta


def registrar_manifesto(modelo, pasta, status):
    """Cria ou atualiza o manifesto do treinamento."""
    manifesto = pasta / "manifest.txt"

    data = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    parametros = [
        f"Modelo: {modelo.upper()}",
        f"Status: {status}",
        f"Última atualização: {data}",
        f"Épocas configuradas: {args.epochs}",
        f"Batch size: {args.batch}",
        f"Tamanho da imagem: {args.imgsz}",
        f"Dispositivo: {device}",
        f"Workers: {args.workers}",
    ]

    if modelo == "yolo":
        parametros.append(f"Dataset: {DIR_DATASET}")
    else:
        parametros.append(f"Limite de imagens: {args.limit}")

    parametros.append("\nPesos disponíveis:")

    checkpoints = sorted(
        list(pasta.glob("*.pt")) + list(pasta.glob("*.pth"))
    )

    if checkpoints:
        for checkpoint in checkpoints:
            tamanho = checkpoint.stat().st_size / (1024 * 1024)
            parametros.append(f"- {checkpoint.name} ({tamanho:.1f} MB)")
    else:
        parametros.append("- Nenhum checkpoint encontrado.")

    with open(manifesto, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(parametros) + "\n")


def checar_temperatura():
    """Pausa o treinamento caso a GPU ultrapasse o limite configurado."""
    if device.type != "cuda" or args.temp_limit <= 0:
        return

    try:
        comando = [
            "nvidia-smi",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader",
        ]

        temperatura = float(
            subprocess.check_output(comando, text=True).strip().splitlines()[0]
        )

        if temperatura >= args.temp_limit:
            limite = args.temp_limit - 6
            print(f"\nGPU a {temperatura:.0f}°C. Aguardando resfriamento...")

            while temperatura > limite:
                time.sleep(15)
                temperatura = float(
                    subprocess.check_output(comando, text=True).strip().splitlines()[0]
                )

            print(f"GPU resfriada: {temperatura:.0f}°C. Continuando treinamento.\n")

    except Exception:
        # O treinamento continua mesmo se não for possível consultar a temperatura.
        pass


def monitorar_batch(trainer):
    """Verifica a temperatura a cada 50 batches do YOLO."""
    monitorar_batch.contador += 1

    if monitorar_batch.contador % 50 == 0:
        checar_temperatura()


monitorar_batch.contador = 0


def treinar_yolo(data_yaml):
    """Treina o YOLOv8 e salva somente yolo_model.pt."""
    from ultralytics import YOLO

    pasta = criar_pasta_treinamento("yolo", "yolo_model.pt")
    checkpoint = pasta / "yolo_model.pt"

    # Cria o manifesto antes de iniciar o treinamento.
    registrar_manifesto("yolo", pasta, "Em andamento")

    resume = False

    if checkpoint.is_file():
        modelo = YOLO(str(checkpoint))
        resume = True

        try:
            dados = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=False,
            )

            epocas_concluidas = dados.get("epoch", -1) + 1

            if epocas_concluidas >= args.epochs:
                args.epochs += epocas_concluidas
                print(
                    f"Checkpoint com {epocas_concluidas} épocas. "
                    f"Nova meta: {args.epochs}."
                )
            else:
                print(f"Retomando treinamento da época {epocas_concluidas + 1}.")

        except Exception:
            print("Checkpoint encontrado. Tentando retomar o treinamento.")

    else:
        # Usa os pesos pré-treinados do YOLOv8.
        modelo = YOLO("yolov8s.pt")
        print("Iniciando novo treinamento com YOLOv8s.")

    def salvar_checkpoint(trainer):
        """Salva somente o último checkpoint do YOLO."""
        checar_temperatura()

        pasta_pesos = Path(trainer.save_dir) / "weights"
        origem = pasta_pesos / "last.pt"

        if origem.is_file():
            shutil.copy2(origem, checkpoint)

        epoca = trainer.epoch + 1

        registrar_manifesto("yolo", pasta, "Em andamento")

        print(f"Checkpoint salvo: época {epoca}/{args.epochs}")

    modelo.add_callback("on_train_batch_end", monitorar_batch)
    modelo.add_callback("on_train_epoch_end", salvar_checkpoint)

    modelo.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=str(device),
        workers=args.workers,
        project=str(DIR_TEMP),
        name="yolo",
        exist_ok=True,
        resume=resume,
    )

    registrar_manifesto("yolo", pasta, "Concluído")

    print(f"Treinamento concluído. Pesos salvos em: {checkpoint}")


def collate_fn(batch):
    """Agrupa imagens e anotações para o Faster R-CNN."""
    return tuple(zip(*batch))


def treinar_faster():
    """Treina o Faster R-CNN e salva somente faster_model.pth."""
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms.functional as TF
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    extensoes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    class RDDDataset(Dataset):
        def __init__(self, limite):
            pasta_imagens = DIR_DATASET / "train" / "images"
            pasta_labels = DIR_DATASET / "train" / "labels"

            imagens = [
                p for p in pasta_imagens.iterdir()
                if p.suffix.lower() in extensoes
                and (pasta_labels / f"{p.stem}.txt").is_file()
            ]

            random.seed(42)
            self.imagens = random.sample(imagens, min(limite, len(imagens)))
            self.pasta_labels = pasta_labels

            if not self.imagens:
                raise ValueError("Nenhuma imagem com anotação foi encontrada.")

        def __len__(self):
            return len(self.imagens)

        def __getitem__(self, indice):
            caminho = self.imagens[indice]

            with Image.open(caminho) as imagem:
                imagem = imagem.convert("RGB")
                largura, altura = imagem.size
                tensor = TF.to_tensor(imagem)

            caixas = []
            classes = []

            arquivo_label = self.pasta_labels / f"{caminho.stem}.txt"

            for linha in arquivo_label.read_text(encoding="utf-8").splitlines():
                partes = linha.split()

                if len(partes) < 5:
                    continue

                classe, cx, cy, largura_box, altura_box = map(float, partes[:5])

                x1 = (cx - largura_box / 2) * largura
                y1 = (cy - altura_box / 2) * altura
                x2 = (cx + largura_box / 2) * largura
                y2 = (cy + altura_box / 2) * altura

                if x2 > x1 + 1 and y2 > y1 + 1:
                    caixas.append([x1, y1, x2, y2])
                    classes.append(int(classe) + 1)

            alvo = {
                "boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(classes, dtype=torch.int64),
            }

            return tensor, alvo

    pasta = criar_pasta_treinamento("faster", "faster_model.pth")
    checkpoint = pasta / "faster_model.pth"

    # Cria o manifesto antes de iniciar o treinamento.
    registrar_manifesto("faster", pasta, "Em andamento")

    if checkpoint.is_file():
        print("Carregando pesos anteriores do Faster R-CNN.")

        modelo = fasterrcnn_resnet50_fpn(
            weights=None,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )

    else:
        print("Iniciando novo Faster R-CNN.")

        modelo = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )

    modelo.roi_heads.box_predictor = FastRCNNPredictor(
        modelo.roi_heads.box_predictor.cls_score.in_features,
        5,
    )

    if checkpoint.is_file():
        modelo.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=False)
        )

    modelo.to(device)

    otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    dataset = RDDDataset(args.limit)

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )

    for epoca in range(1, args.epochs + 1):
        modelo.train()
        perda_total = 0

        for passo, (imagens, alvos) in enumerate(loader, start=1):
            if passo % 50 == 0:
                checar_temperatura()

            imagens = [imagem.to(device) for imagem in imagens]
            alvos = [
                {k: v.to(device) for k, v in alvo.items()}
                for alvo in alvos
            ]

            otimizador.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                perdas = sum(modelo(imagens, alvos).values())

            scaler.scale(perdas).backward()
            scaler.step(otimizador)
            scaler.update()

            perda_total += perdas.item()

        # Salva os pesos ao final de cada época.
        torch.save(modelo.state_dict(), checkpoint)

        media = perda_total / len(loader)

        registrar_manifesto("faster", pasta, "Em andamento")

        print(
            f"Época {epoca}/{args.epochs} - "
            f"Loss: {media:.4f} - Checkpoint salvo."
        )

    registrar_manifesto("faster", pasta, "Concluído")

    print(f"Treinamento concluído. Pesos salvos em: {checkpoint}")


if __name__ == "__main__":
    try:
        data_yaml = validar_dados()

        if args.target == "yolo":
            treinar_yolo(data_yaml)
        else:
            treinar_faster()

    except KeyboardInterrupt:
        print("\nTreinamento interrompido. Os últimos checkpoints foram preservados.")

    finally:
        # Remove somente os arquivos temporários deste treinamento.
        if DIR_TEMP.exists():
            shutil.rmtree(DIR_TEMP, ignore_errors=True)
