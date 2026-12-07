"""
Treinamento de YOLOv8 e Faster R-CNN com o dataset RDD2022.

Cada modelo possui um manifesto principal com seu estado atual.
Cada treinamento possui um manifesto individual na pasta avaliacoes/.

Os checkpoints são salvos ao final de cada época.
"""

import os
import json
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
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    caminho = Path(os.getenv(nome, padrao))
    return caminho if caminho.is_absolute() else ROOT / caminho


# Configurações do projeto
DIR_DATASET = caminho_env("DATASET_DIR", "./dataset_rdd")
DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")
DIR_CONFIG = DIR_DATASET / "data.yaml"
DIR_TEMP = ROOT / ".treino_temp"


# Argumentos
parser = argparse.ArgumentParser(
    description="Treinamento YOLOv8 e Faster R-CNN"
)

parser.add_argument(
    "target",
    nargs="?",
    choices=["yolo", "faster"],
    default="yolo"
)

parser.add_argument(
    "epochs",
    nargs="?",
    type=int,
    default=int(os.getenv("EPOCHS", 10))
)

parser.add_argument(
    "batch",
    nargs="?",
    type=int,
    default=int(os.getenv("BATCH_SIZE", 8))
)

parser.add_argument(
    "limit",
    nargs="?",
    type=int,
    default=int(os.getenv("FASTER_IMAGE_LIMIT", 0)),
    help="Limite de imagens do Faster R-CNN (0 = utilizar todas)"
)

parser.add_argument(
    "--device",
    choices=["auto", "cpu", "cuda"],
    default=os.getenv("DEVICE", "auto").lower()
)

parser.add_argument(
    "--imgsz",
    type=int,
    default=int(os.getenv("IMAGE_SIZE", 640))
)

parser.add_argument(
    "--workers",
    type=int,
    default=int(os.getenv("NUM_WORKERS", 2))
)

parser.add_argument(
    "--gpu-frac",
    type=float,
    default=float(os.getenv("GPU_MEMORY_LIMIT", 0.85))
)

parser.add_argument(
    "--temp-limit",
    type=float,
    default=float(os.getenv("GPU_TEMP_LIMIT", 76))
)

parser.add_argument(
    "--novo",
    action="store_true",
    help="Inicia um novo treinamento"
)

args = parser.parse_args()

if args.epochs < 1:
    parser.error("A quantidade de épocas deve ser maior que zero.")

if args.batch < 1:
    parser.error("O batch size deve ser maior que zero.")

if args.limit < 0:
    parser.error("O limite de imagens não pode ser negativo.")

if not 0 < args.gpu_frac <= 1:
    parser.error("GPU_MEMORY_LIMIT deve estar entre 0 e 1.")


# Dispositivo de execução
if args.device == "auto":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
else:
    device = torch.device(args.device)


if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA foi solicitada, mas não está disponível."
    )


if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)


print(f"Dispositivo selecionado: {device}")


# Guarda informações do treinamento atual para atualizar
# os manifestos caso ocorra uma interrupção ou erro.
contexto_treinamento = None


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def data_atual():
    """Retorna a data e hora no formato ISO."""
    return datetime.datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


def salvar_json(caminho, dados):
    """Salva um arquivo JSON formatado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)

    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(
            dados,
            arquivo,
            ensure_ascii=False,
            indent=4
        )


def carregar_json(caminho):
    """Carrega um JSON ou retorna um dicionário vazio."""
    if caminho is None or not caminho.is_file():
        return {}

    try:
        with open(caminho, "r", encoding="utf-8") as arquivo:
            return json.load(arquivo)
    except (json.JSONDecodeError, OSError):
        return {}


def validar_dados():
    """Verifica o dataset e prepara o arquivo de configuração."""

    if not DIR_CONFIG.is_file():
        raise FileNotFoundError(
            f"Configuração não encontrada: {DIR_CONFIG}"
        )

    pastas = [
        DIR_DATASET / "train" / "images",
        DIR_DATASET / "train" / "labels",
        DIR_DATASET / "val" / "images",
    ]

    for pasta in pastas:
        if not pasta.is_dir():
            raise FileNotFoundError(
                f"Diretório não encontrado: {pasta}"
            )

    with open(DIR_CONFIG, "r", encoding="utf-8") as arquivo:
        config = yaml.safe_load(arquivo)

    config["path"] = str(DIR_DATASET.resolve())

    DIR_TEMP.mkdir(parents=True, exist_ok=True)

    yaml_temp = DIR_TEMP / "data.yaml"

    with open(yaml_temp, "w", encoding="utf-8") as arquivo:
        yaml.safe_dump(config, arquivo, sort_keys=False)

    return yaml_temp


def criar_pasta_treinamento(modelo, checkpoint_nome):
    """Cria uma pasta nova ou localiza um treinamento anterior."""

    pasta_modelo = DIR_MODELS / modelo
    pasta_modelo.mkdir(parents=True, exist_ok=True)

    if not args.novo:
        treinamentos = sorted(
            [
                p for p in pasta_modelo.iterdir()
                if p.is_dir() and p.name != "avaliacoes"
            ],
            reverse=True,
        )

        for pasta in treinamentos:
            if (pasta / checkpoint_nome).is_file():
                print(
                    f"Treinamento anterior encontrado: {pasta.name}"
                )
                return pasta

    nome = datetime.datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    pasta = pasta_modelo / nome
    contador = 2

    while pasta.exists():
        pasta = pasta_modelo / f"{nome}_{contador}"
        contador += 1

    pasta.mkdir(parents=True)

    print(f"Nova pasta de treinamento: {pasta}")

    return pasta


def listar_avaliacoes(modelo, pasta):
    """Lista as avaliações existentes para uma pasta de treinamento."""

    pasta_avaliacoes = DIR_MODELS / modelo / "avaliacoes"

    if not pasta_avaliacoes.is_dir():
        return []

    avaliacoes = []

    for arquivo in pasta_avaliacoes.glob(f"{pasta.name}*.json"):
        nome = arquivo.name

        if nome == f"{pasta.name}.json":
            avaliacoes.append((1, arquivo))
            continue

        prefixo = f"{pasta.name}_e"

        if nome.startswith(prefixo) and nome.endswith(".json"):
            sufixo = nome[len(prefixo):-5]

            if sufixo.isdigit():
                avaliacoes.append((int(sufixo), arquivo))

    return sorted(avaliacoes, key=lambda item: item[0])


def ultima_avaliacao(modelo, pasta):
    """Retorna a avaliação mais recente, sem alterar o histórico."""

    avaliacoes = listar_avaliacoes(modelo, pasta)

    if not avaliacoes:
        return None

    return avaliacoes[-1][1]


def caminho_avaliacao(modelo, pasta):
    """Gera o caminho da próxima avaliação, sem sobrescrever as anteriores."""

    pasta_avaliacoes = DIR_MODELS / modelo / "avaliacoes"
    avaliacoes = listar_avaliacoes(modelo, pasta)

    proxima_etapa = (
        avaliacoes[-1][0] + 1
        if avaliacoes
        else 1
    )

    return pasta_avaliacoes / f"{pasta.name}_e{proxima_etapa}.json"


def atualizar_manifesto_principal(
    modelo,
    pasta,
    checkpoint_nome,
    status,
    epocas_concluidas,
    epocas_meta,
    continuacao
):
    """Atualiza o manifesto principal do modelo."""

    pasta_modelo = DIR_MODELS / modelo
    manifesto = pasta_modelo / "manifest.json"
    checkpoint = pasta / checkpoint_nome

    if checkpoint.is_file():
        tamanho = checkpoint.stat().st_size / (1024 * 1024)

        caminho_checkpoint = checkpoint.relative_to(
            pasta_modelo
        ).as_posix()

        dados_checkpoint = {
            "arquivo": caminho_checkpoint,
            "tamanho_mb": round(tamanho, 2)
        }
    else:
        dados_checkpoint = None

    dados = {
        "modelo": modelo.upper(),
        "status": status,
        "atualizado_em": data_atual(),
        "ultimo_treinamento": pasta.name,
        "epocas_concluidas": epocas_concluidas,
        "epocas_meta": epocas_meta,
        "continuacao": continuacao,
        "checkpoint": dados_checkpoint,
        "avaliacoes": "avaliacoes/"
    }

    salvar_json(manifesto, dados)


def atualizar_manifesto_avaliacao(
    modelo,
    pasta,
    status,
    epocas_concluidas,
    epocas_anteriores,
    epocas_etapa,
    epocas_meta,
    continuacao,
    metricas=None,
    status_avaliacao=None
):
    """Cria ou atualiza o manifesto individual."""

    caminho = (
        contexto_treinamento.get("arquivo_avaliacao")
        if contexto_treinamento is not None
        else None
    )

    if caminho is None:
        caminho = caminho_avaliacao(modelo, pasta)

    dados = carregar_json(caminho)

    dados["experimento"] = {
        "modelo": modelo.upper(),
        "treinamento": pasta.name,
        "status": status,
        "atualizado_em": data_atual()
    }

    dados["treinamento"] = {
        "epocas": epocas_meta,
        "epocas_concluidas": epocas_concluidas,
        "epocas_anteriores": epocas_anteriores,
        "epocas_etapa": epocas_etapa,
        "batch_size": args.batch,
        "tamanho_imagem": args.imgsz,
        "dispositivo": str(device),
        "workers": args.workers,
        "dataset": str(DIR_DATASET),
        "continuacao": continuacao
    }

    if modelo == "faster":
        dados["treinamento"]["limite_imagens"] = args.limit

    if "avaliacao" not in dados:
        dados["avaliacao"] = {}

    if status_avaliacao is not None:
        dados["avaliacao"]["status"] = status_avaliacao

    if metricas is not None:
        dados["avaliacao"].update(metricas)

    dados["checkpoints"] = []

    checkpoint_nome = (
        "yolo_model.pt"
        if modelo == "yolo"
        else "faster_model.pth"
    )

    checkpoint = pasta / checkpoint_nome

    if checkpoint.is_file():
        tamanho = checkpoint.stat().st_size / (1024 * 1024)

        dados["checkpoints"].append({
            "arquivo": f"../{pasta.name}/{checkpoint_nome}",
            "tamanho_mb": round(tamanho, 2)
        })

    salvar_json(caminho, dados)


def definir_contexto(
    modelo,
    pasta,
    checkpoint_nome,
    epocas_concluidas,
    epocas_anteriores,
    epocas_etapa,
    epocas_meta,
    continuacao,
    arquivo_avaliacao
):
    """Registra os dados necessários para tratar interrupções."""

    global contexto_treinamento

    contexto_treinamento = {
        "modelo": modelo,
        "pasta": pasta,
        "checkpoint_nome": checkpoint_nome,
        "epocas_concluidas": epocas_concluidas,
        "epocas_anteriores": epocas_anteriores,
        "epocas_etapa": epocas_etapa,
        "epocas_meta": epocas_meta,
        "continuacao": continuacao,
        "arquivo_avaliacao": arquivo_avaliacao
    }


def atualizar_progresso(epocas_concluidas):
    """Atualiza a contagem de épocas do contexto atual."""

    if contexto_treinamento is not None:
        contexto_treinamento["epocas_concluidas"] = (
            epocas_concluidas
        )


def registrar_status_final(status):
    """Atualiza os manifestos após interrupção ou erro."""

    if contexto_treinamento is None:
        return

    dados = contexto_treinamento

    modelo = dados["modelo"]
    pasta = dados["pasta"]

    status_avaliacao = (
        "Não realizada"
        if modelo == "faster"
        else "Pendente"
    )

    atualizar_manifesto_avaliacao(
        modelo=modelo,
        pasta=pasta,
        status=status,
        epocas_concluidas=dados["epocas_concluidas"],
        epocas_anteriores=dados["epocas_anteriores"],
        epocas_etapa=dados["epocas_etapa"],
        epocas_meta=dados["epocas_meta"],
        continuacao=dados["continuacao"],
        status_avaliacao=status_avaliacao
    )

    atualizar_manifesto_principal(
        modelo=modelo,
        pasta=pasta,
        checkpoint_nome=dados["checkpoint_nome"],
        status=status,
        epocas_concluidas=dados["epocas_concluidas"],
        epocas_meta=dados["epocas_meta"],
        continuacao=dados["continuacao"]
    )


# ============================================================
# MONITORAMENTO DA GPU
# ============================================================

def checar_temperatura():
    """Pausa o treinamento caso a GPU ultrapasse o limite."""

    if device.type != "cuda" or args.temp_limit <= 0:
        return

    try:
        comando = [
            "nvidia-smi",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader",
        ]

        temperatura = float(
            subprocess.check_output(
                comando,
                text=True
            ).strip().splitlines()[0]
        )

        if temperatura >= args.temp_limit:
            limite = args.temp_limit - 6

            print(
                f"\nGPU a {temperatura:.0f}°C. "
                "Aguardando resfriamento..."
            )

            while temperatura > limite:
                time.sleep(15)

                temperatura = float(
                    subprocess.check_output(
                        comando,
                        text=True
                    ).strip().splitlines()[0]
                )

            print(
                f"GPU resfriada: {temperatura:.0f}°C. "
                "Continuando treinamento.\n"
            )

    except Exception:
        pass


def monitorar_batch(trainer):
    """Verifica a temperatura a cada 50 batches."""

    monitorar_batch.contador += 1

    if monitorar_batch.contador % 50 == 0:
        checar_temperatura()


monitorar_batch.contador = 0


# ============================================================
# YOLO
# ============================================================

def extrair_metricas_yolo(modelo):
    """Extrai as métricas da última validação realizada."""

    treinador = getattr(modelo, "trainer", None)

    if treinador is None:
        return {}

    resultados = getattr(treinador, "metrics", {})

    if not isinstance(resultados, dict):
        return {}

    metricas = {}

    correspondencias = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)"
    }

    for nome, chave in correspondencias.items():
        valor = resultados.get(chave)

        if valor is not None:
            metricas[nome] = round(float(valor), 5)

    return metricas


def treinar_yolo(data_yaml):
    """Treina ou continua o YOLOv8."""

    from ultralytics import YOLO

    pasta = criar_pasta_treinamento(
        "yolo",
        "yolo_model.pt"
    )

    checkpoint = pasta / "yolo_model.pt"

    arquivo_anterior = ultima_avaliacao("yolo", pasta)

    dados_avaliacao = carregar_json(arquivo_anterior)

    dados_treinamento = dados_avaliacao.get(
        "treinamento",
        {}
    )

    epocas_concluidas = int(
        dados_treinamento.get("epocas_concluidas", 0)
    )

    epocas_anteriores = int(
        dados_treinamento.get("epocas_anteriores", 0)
    )

    resume = False
    continuacao = False
    epocas_treinamento = args.epochs
    epocas_meta = args.epochs

    if checkpoint.is_file():

        dados_checkpoint = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False
        )

        epocas_etapa_concluidas = (
            int(dados_checkpoint.get("epoch", -1)) + 1
        )

        configuracoes = dados_checkpoint.get(
            "train_args",
            {}
        )

        if not isinstance(configuracoes, dict):
            configuracoes = {}

        epocas_originais = int(
            configuracoes.get("epochs", args.epochs)
        )

        # Recupera a base da etapa atual.
        base_etapa = epocas_anteriores

        # Confere se o manifesto está atualizado em relação ao checkpoint.
        epocas_checkpoint_global = (
            base_etapa + epocas_etapa_concluidas
        )

        epocas_concluidas = max(
            epocas_concluidas,
            epocas_checkpoint_global
        )

        meta_etapa_anterior = (
            base_etapa + epocas_originais
        )

        # Não há necessidade de treinar novamente.
        if args.epochs <= epocas_concluidas:

            print(
                f"O modelo já possui {epocas_concluidas} "
                "épocas concluídas."
            )

            print(
                f"A meta solicitada é {args.epochs}."
            )

            print(
                "Nenhum treinamento adicional será realizado."
            )

            return

        # Retoma o treinamento original somente se a meta
        # solicitada for exatamente a meta daquela etapa.
        if (
            epocas_etapa_concluidas < epocas_originais
            and args.epochs == meta_etapa_anterior
        ):

            modelo = YOLO(str(checkpoint))

            resume = True
            continuacao = True

            epocas_anteriores = base_etapa
            epocas_treinamento = epocas_originais
            epocas_meta = meta_etapa_anterior

            print(
                f"Treinamento interrompido na época "
                f"{epocas_etapa_concluidas}/{epocas_originais} "
                "da etapa atual."
            )

            print(
                f"Retomando treinamento. "
                f"Meta acumulada: {epocas_meta} épocas."
            )

        else:

            # A meta mudou. Inicia uma nova etapa usando
            # os pesos existentes, sem recuperar o otimizador.
            epocas_anteriores = epocas_concluidas

            epocas_treinamento = (
                args.epochs - epocas_concluidas
            )

            epocas_meta = args.epochs

            continuacao = True

            modelo = YOLO(str(checkpoint))

            print(
                f"Épocas anteriores: {epocas_concluidas}."
            )

            print(
                f"Nova meta acumulada: {epocas_meta} épocas."
            )

            print(
                f"Épocas adicionais: {epocas_treinamento}."
            )

    else:

        modelo = YOLO("yolov8s.pt")

        epocas_anteriores = 0
        epocas_concluidas = 0
        epocas_treinamento = args.epochs
        epocas_meta = args.epochs

        print("Iniciando novo treinamento com YOLOv8s.")

    arquivo_avaliacao = caminho_avaliacao("yolo", pasta)

    definir_contexto(
        modelo="yolo",
        pasta=pasta,
        checkpoint_nome="yolo_model.pt",
        epocas_concluidas=epocas_concluidas,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=epocas_meta,
        continuacao=continuacao,
        arquivo_avaliacao=arquivo_avaliacao
    )

    atualizar_manifesto_avaliacao(
        modelo="yolo",
        pasta=pasta,
        status="Em andamento",
        epocas_concluidas=epocas_concluidas,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=epocas_meta,
        continuacao=continuacao,
        status_avaliacao="Aguardando validação"
    )

    atualizar_manifesto_principal(
        modelo="yolo",
        pasta=pasta,
        checkpoint_nome="yolo_model.pt",
        status="Em andamento",
        epocas_concluidas=epocas_concluidas,
        epocas_meta=epocas_meta,
        continuacao=continuacao
    )

    def salvar_checkpoint(trainer):
        """Copia o último checkpoint salvo pelo Ultralytics."""

        checar_temperatura()

        pasta_pesos = Path(trainer.save_dir) / "weights"
        origem = pasta_pesos / "last.pt"

        if not origem.is_file():
            return

        shutil.copy2(origem, checkpoint)

        progresso = (
            epocas_anteriores + trainer.epoch + 1
        )

        progresso = min(progresso, epocas_meta)

        atualizar_progresso(progresso)

        atualizar_manifesto_principal(
            modelo="yolo",
            pasta=pasta,
            checkpoint_nome="yolo_model.pt",
            status="Em andamento",
            epocas_concluidas=progresso,
            epocas_meta=epocas_meta,
            continuacao=continuacao
        )

        atualizar_manifesto_avaliacao(
            modelo="yolo",
            pasta=pasta,
            status="Em andamento",
            epocas_concluidas=progresso,
            epocas_anteriores=epocas_anteriores,
            epocas_etapa=epocas_treinamento,
            epocas_meta=epocas_meta,
            continuacao=continuacao,
            status_avaliacao="Aguardando validação"
        )

        print(
            f"Checkpoint salvo: época "
            f"{progresso}/{epocas_meta}."
        )

    monitorar_batch.contador = 0

    modelo.add_callback(
        "on_train_batch_end",
        monitorar_batch
    )

    modelo.add_callback(
        "on_model_save",
        salvar_checkpoint
    )

    modelo.train(
        data=str(data_yaml),
        epochs=epocas_treinamento,
        batch=args.batch,
        imgsz=args.imgsz,
        device=str(device),
        workers=args.workers,
        project=str(DIR_TEMP),
        name="yolo",
        exist_ok=True,
        resume=resume,
    )

    metricas = extrair_metricas_yolo(modelo)

    epocas_concluidas = epocas_meta

    atualizar_progresso(epocas_concluidas)

    status_avaliacao = (
        "Concluída"
        if metricas
        else "Métricas indisponíveis"
    )

    atualizar_manifesto_avaliacao(
        modelo="yolo",
        pasta=pasta,
        status="Concluído",
        epocas_concluidas=epocas_concluidas,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=epocas_meta,
        continuacao=continuacao,
        metricas=metricas,
        status_avaliacao=status_avaliacao
    )

    atualizar_manifesto_principal(
        modelo="yolo",
        pasta=pasta,
        checkpoint_nome="yolo_model.pt",
        status="Concluído",
        epocas_concluidas=epocas_concluidas,
        epocas_meta=epocas_meta,
        continuacao=continuacao
    )

    print(
        f"Treinamento concluído. "
        f"Pesos salvos em: {checkpoint}"
    )

    print(
        f"Avaliação registrada em: {arquivo_avaliacao}"
    )


# ============================================================
# FASTER R-CNN
# ============================================================

def collate_fn(batch):
    """Agrupa imagens e anotações para o Faster R-CNN."""
    return tuple(zip(*batch))


class RDDDataset(Dataset):
    """Dataset RDD2022 com anotações no formato YOLO."""

    EXTENSOES = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    def __init__(self, limite):
        pasta_imagens = DIR_DATASET / "train" / "images"
        pasta_labels = DIR_DATASET / "train" / "labels"

        imagens = [
            p for p in pasta_imagens.iterdir()
            if p.suffix.lower() in self.EXTENSOES
            and (pasta_labels / f"{p.stem}.txt").is_file()
        ]

        imagens = sorted(imagens)
        random.seed(42)

        if limite > 0:
            self.imagens = random.sample(
                imagens,
                min(limite, len(imagens))
            )
        else:
            self.imagens = imagens

        self.pasta_labels = pasta_labels

        if not self.imagens:
            raise ValueError(
                "Nenhuma imagem com anotação foi encontrada."
            )

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, indice):
        import torchvision.transforms.functional as TF

        caminho = self.imagens[indice]

        with Image.open(caminho) as imagem:
            imagem = imagem.convert("RGB")
            largura, altura = imagem.size
            tensor = TF.to_tensor(imagem)

        caixas = []
        classes = []

        arquivo_label = self.pasta_labels / f"{caminho.stem}.txt"

        for linha in arquivo_label.read_text(
            encoding="utf-8"
        ).splitlines():
            partes = linha.split()

            if len(partes) < 5:
                continue

            (
                classe,
                cx,
                cy,
                largura_box,
                altura_box
            ) = map(float, partes[:5])

            x1 = (cx - largura_box / 2) * largura
            y1 = (cy - altura_box / 2) * altura
            x2 = (cx + largura_box / 2) * largura
            y2 = (cy + altura_box / 2) * altura

            if x2 > x1 + 1 and y2 > y1 + 1:
                caixas.append([x1, y1, x2, y2])
                classes.append(int(classe) + 1)

        alvo = {
            "boxes": torch.tensor(
                caixas,
                dtype=torch.float32
            ).reshape(-1, 4),
            "labels": torch.tensor(
                classes,
                dtype=torch.int64
            ),
        }

        return tensor, alvo


def treinar_faster():
    """Treina o Faster R-CNN utilizando os pesos anteriores."""

    from tqdm import tqdm

    from torch.utils.data import DataLoader
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn
    )
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_Weights
    )
    from torchvision.models.detection.faster_rcnn import (
        FastRCNNPredictor
    )

    pasta = criar_pasta_treinamento(
        "faster",
        "faster_model.pth"
    )

    checkpoint = pasta / "faster_model.pth"

    arquivo_anterior = ultima_avaliacao(
        "faster",
        pasta
    )

    dados_avaliacao = carregar_json(
        arquivo_anterior
    )

    dados_treinamento = dados_avaliacao.get(
        "treinamento",
        {}
    )

    epocas_concluidas = int(
        dados_treinamento.get("epocas_concluidas", 0)
    )

    if args.epochs <= epocas_concluidas:

        print(
            f"O modelo já possui {epocas_concluidas} "
            "épocas concluídas."
        )

        print(
            f"A meta solicitada é {args.epochs}."
        )

        print(
            "Nenhum treinamento adicional será realizado."
        )

        return

    # Ao retomar, utiliza a quantidade efetivamente concluída
    # como base para calcular as épocas restantes.
    epocas_anteriores = epocas_concluidas

    epocas_treinamento = (
        args.epochs - epocas_concluidas
    )

    continuacao = checkpoint.is_file()

    print(
        f"Épocas anteriores: {epocas_anteriores}."
    )

    print(
        f"Épocas adicionais: {epocas_treinamento}."
    )

    print(
        f"Nova meta acumulada: {args.epochs}."
    )

    if continuacao:

        print(
            "Carregando pesos anteriores do Faster R-CNN."
        )

        modelo = fasterrcnn_resnet50_fpn(
            weights=None,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )

    else:

        print(
            "Iniciando novo Faster R-CNN."
        )

        modelo = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )

    modelo.roi_heads.box_predictor = FastRCNNPredictor(
        modelo.roi_heads.box_predictor.cls_score.in_features,
        5,
    )

    if continuacao:

        modelo.load_state_dict(
            torch.load(
                checkpoint,
                map_location=device,
                weights_only=False
            )
        )

    modelo.to(device)

    arquivo_avaliacao = caminho_avaliacao("faster", pasta)

    definir_contexto(
        modelo="faster",
        pasta=pasta,
        checkpoint_nome="faster_model.pth",
        epocas_concluidas=epocas_concluidas,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=args.epochs,
        continuacao=continuacao,
        arquivo_avaliacao=arquivo_avaliacao
    )

    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=1e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    dataset = RDDDataset(args.limit)

    print(
        f"Imagens selecionadas para treinamento: "
        f"{len(dataset)} de "
        f"{sum(1 for p in (DIR_DATASET / 'train' / 'images').iterdir() if p.suffix.lower() in RDDDataset.EXTENSOES)}.",
        flush=True
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    print(
        f"Batches por época: {len(loader)} | "
        f"Batch size: {args.batch} | Workers: {args.workers}",
        flush=True
    )

    atualizar_manifesto_avaliacao(
        modelo="faster",
        pasta=pasta,
        status="Em andamento",
        epocas_concluidas=epocas_concluidas,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=args.epochs,
        continuacao=continuacao,
        status_avaliacao="Não realizada"
    )

    atualizar_manifesto_principal(
        modelo="faster",
        pasta=pasta,
        checkpoint_nome="faster_model.pth",
        status="Em andamento",
        epocas_concluidas=epocas_concluidas,
        epocas_meta=args.epochs,
        continuacao=continuacao
    )

    for epoca in range(1, epocas_treinamento + 1):

        modelo.train()

        perda_total = 0

        barra = tqdm(
            loader,
            desc=f"Época {epocas_concluidas + epoca}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True
        )

        for passo, (imagens, alvos) in enumerate(
            barra,
            start=1
        ):

            if passo % 50 == 0:
                checar_temperatura()

            imagens = [
                imagem.to(device)
                for imagem in imagens
            ]

            alvos = [
                {
                    k: v.to(device)
                    for k, v in alvo.items()
                }
                for alvo in alvos
            ]

            otimizador.zero_grad()

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):

                perdas = sum(
                    modelo(imagens, alvos).values()
                )

            scaler.scale(perdas).backward()
            scaler.step(otimizador)
            scaler.update()

            valor_perda = perdas.item()
            perda_total += valor_perda

            barra.set_postfix(
                loss=f"{valor_perda:.4f}",
                media=f"{perda_total / passo:.4f}"
            )

        # Salva os pesos ao final de cada época.
        torch.save(
            modelo.state_dict(),
            checkpoint
        )

        media = perda_total / len(loader)

        epocas_concluidas = (
            epocas_anteriores + epoca
        )

        atualizar_progresso(epocas_concluidas)

        atualizar_manifesto_avaliacao(
            modelo="faster",
            pasta=pasta,
            status="Em andamento",
            epocas_concluidas=epocas_concluidas,
            epocas_anteriores=epocas_anteriores,
            epocas_etapa=epocas_treinamento,
            epocas_meta=args.epochs,
            continuacao=continuacao,
            status_avaliacao="Não realizada"
        )

        atualizar_manifesto_principal(
            modelo="faster",
            pasta=pasta,
            checkpoint_nome="faster_model.pth",
            status="Em andamento",
            epocas_concluidas=epocas_concluidas,
            epocas_meta=args.epochs,
            continuacao=continuacao
        )

        print(
            f"Época {epocas_concluidas}/{args.epochs} - "
            f"Loss: {media:.4f} - Checkpoint salvo.",
            flush=True
        )

    atualizar_manifesto_avaliacao(
        modelo="faster",
        pasta=pasta,
        status="Concluído",
        epocas_concluidas=args.epochs,
        epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento,
        epocas_meta=args.epochs,
        continuacao=continuacao,
        status_avaliacao="Pendente"
    )

    atualizar_manifesto_principal(
        modelo="faster",
        pasta=pasta,
        checkpoint_nome="faster_model.pth",
        status="Concluído",
        epocas_concluidas=args.epochs,
        epocas_meta=args.epochs,
        continuacao=continuacao
    )

    print(
        f"Treinamento concluído. "
        f"Pesos salvos em: {checkpoint}"
    )

    print(
        f"Manifesto individual: {arquivo_avaliacao}"
    )


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":

    try:

        data_yaml = validar_dados()

        if args.target == "yolo":
            treinar_yolo(data_yaml)

        else:
            treinar_faster()

    except KeyboardInterrupt:

        registrar_status_final("Interrompido")

        print(
            "\nTreinamento interrompido. "
            "Os últimos checkpoints foram preservados."
        )

    except Exception:

        registrar_status_final("Erro")

        import traceback

        traceback.print_exc()

        print(
            "\nOcorreu um erro durante o treinamento. "
            "Verifique o traceback acima."
        )

    finally:

        if DIR_TEMP.exists():
            shutil.rmtree(
                DIR_TEMP,
                ignore_errors=True
            )
