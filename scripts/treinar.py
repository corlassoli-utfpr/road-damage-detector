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
import sys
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

# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":

    try:

        data_yaml = validar_dados()

        if args.target == "yolo":
            from treinar_yolo import treinar_yolo
            treinar_yolo(data_yaml, sys.modules[__name__])
        else:
            from treinar_faster import treinar_faster
            treinar_faster(sys.modules[__name__])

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
