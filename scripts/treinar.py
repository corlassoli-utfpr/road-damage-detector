"""
Treinamento de YOLOv8 e Faster R-CNN com o dataset RDD2022.
Gerencia manifestos (principal e individuais em avaliacoes/) e checkpoints por época.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    p = Path(os.getenv(nome, padrao))
    return p if p.is_absolute() else ROOT / p


DIR_DATASET = caminho_env("DATASET_DIR", "./dataset_rdd")
DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")
DIR_CONFIG = DIR_DATASET / "data.yaml"
DIR_TEMP = ROOT / ".treino_temp"

# Argumentos CLI
parser = argparse.ArgumentParser(description="Treinamento YOLOv8 e Faster R-CNN")
parser.add_argument("target", nargs="?", choices=["yolo", "yolo-n", "yolo-s", "faster"], default="yolo")
parser.add_argument("epochs", nargs="?", type=int, default=int(os.getenv("EPOCHS", 10)))
parser.add_argument("batch", nargs="?", type=int, default=int(os.getenv("BATCH_SIZE", 8)))
parser.add_argument("limit", nargs="?", type=int, default=int(os.getenv("FASTER_IMAGE_LIMIT", 0)),
                    help="Limite de imagens do Faster R-CNN (0 = todas)")
parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=os.getenv("DEVICE", "auto").lower())
parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMAGE_SIZE", 640)))
parser.add_argument("--workers", type=int, default=int(os.getenv("NUM_WORKERS", 2)))
parser.add_argument("--gpu-frac", type=float, default=float(os.getenv("GPU_MEMORY_LIMIT", 0.85)))
parser.add_argument("--temp-limit", type=float, default=float(os.getenv("GPU_TEMP_LIMIT", 76)))
parser.add_argument("--novo", action="store_true", help="Inicia um novo treinamento")
args = parser.parse_args()

# Mantém os registros de cada variante YOLO separados.
args.yolo_variant = "n" if args.target == "yolo-n" else "s"
args.modelo_id = "yolo_n" if args.target == "yolo-n" else ("yolo" if args.target in ("yolo", "yolo-s") else "faster")

if args.epochs < 1 or args.batch < 1 or args.limit < 0 or not (0 < args.gpu_frac <= 1):
    parser.error("Verifique os limites: epochs>=1, batch>=1, limit>=0, 0<gpu-frac<=1.")

device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA foi solicitada, mas não está disponível.")
if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(args.gpu_frac)

print(f"Dispositivo selecionado: {device}")
contexto_treinamento = None


# ============================================================
# FUNÇÕES AUXILIARES E MANIFESTOS
# ============================================================

def data_atual():
    """Retorna a data e hora atual no formato ISO."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def salvar_json(caminho, dados):
    """Salva um dicionário em arquivo JSON formatado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=4)


def carregar_json(caminho):
    """Carrega um arquivo JSON ou retorna um dicionário vazio."""
    if caminho is None or not caminho.is_file():
        return {}
    try:
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def validar_dados():
    """Verifica o dataset e gera data.yaml temporário com caminho absoluto."""
    if not DIR_CONFIG.is_file():
        raise FileNotFoundError(f"Configuração não encontrada: {DIR_CONFIG}")
    for sub in ("train/images", "train/labels", "val/images"):
        if not (DIR_DATASET / sub).is_dir():
            raise FileNotFoundError(f"Diretório não encontrado: {DIR_DATASET / sub}")

    with open(DIR_CONFIG, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["path"] = str(DIR_DATASET.resolve())

    DIR_TEMP.mkdir(parents=True, exist_ok=True)
    yaml_temp = DIR_TEMP / "data.yaml"
    with open(yaml_temp, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return yaml_temp


def criar_pasta_treinamento(modelo, checkpoint_nome):
    """Cria uma pasta nova ou localiza o treinamento anterior mais recente."""
    pasta_modelo = DIR_MODELS / modelo
    pasta_modelo.mkdir(parents=True, exist_ok=True)

    if not args.novo:
        treinamentos = sorted(
            (p for p in pasta_modelo.iterdir() if p.is_dir() and p.name != "avaliacoes"),
            reverse=True,
        )
        for pasta in treinamentos:
            if (pasta / checkpoint_nome).is_file():
                print(f"Treinamento anterior encontrado: {pasta.name}")
                return pasta

    nome = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    pasta = pasta_modelo / nome
    contador = 2
    while pasta.exists():
        pasta = pasta_modelo / f"{nome}_{contador}"
        contador += 1
    pasta.mkdir(parents=True)
    print(f"Nova pasta de treinamento: {pasta}")
    return pasta


def listar_avaliacoes(modelo, pasta):
    """Lista avaliações existentes para uma pasta de treinamento em ordem."""
    pasta_av = DIR_MODELS / modelo / "avaliacoes"
    if not pasta_av.is_dir():
        return []

    avaliacoes = []
    prefixo = f"{pasta.name}_e"
    for arq in pasta_av.glob(f"{pasta.name}*.json"):
        if arq.name == f"{pasta.name}.json":
            avaliacoes.append((1, arq))
        elif arq.name.startswith(prefixo) and arq.stem[len(prefixo):].isdigit():
            avaliacoes.append((int(arq.stem[len(prefixo):]), arq))
    return sorted(avaliacoes, key=lambda item: item[0])


def ultima_avaliacao(modelo, pasta):
    """Retorna o caminho da avaliação mais recente do treinamento."""
    avaliacoes = listar_avaliacoes(modelo, pasta)
    return avaliacoes[-1][1] if avaliacoes else None


def caminho_avaliacao(modelo, pasta):
    """Gera o caminho da próxima avaliação sem sobrescrever as anteriores."""
    avaliacoes = listar_avaliacoes(modelo, pasta)
    proxima = avaliacoes[-1][0] + 1 if avaliacoes else 1
    return DIR_MODELS / modelo / "avaliacoes" / f"{pasta.name}_e{proxima}.json"


def atualizar_manifesto_principal(modelo, pasta, checkpoint_nome, status, epocas_concluidas, epocas_meta, continuacao):
    """Atualiza o manifest.json principal do modelo."""
    pasta_modelo = DIR_MODELS / modelo
    checkpoint = pasta / checkpoint_nome
    dados_ckpt = None
    if checkpoint.is_file():
        dados_ckpt = {
            "arquivo": checkpoint.relative_to(pasta_modelo).as_posix(),
            "tamanho_mb": round(checkpoint.stat().st_size / (1024 * 1024), 2),
        }

    nomes_modelos = {"yolo": "YOLOv8s", "yolo_n": "YOLOv8n", "faster": "Faster R-CNN"}
    salvar_json(pasta_modelo / "manifest.json", {
        "modelo": nomes_modelos.get(modelo, modelo.upper()),
        "status": status,
        "atualizado_em": data_atual(),
        "ultimo_treinamento": pasta.name,
        "epocas_concluidas": epocas_concluidas,
        "epocas_meta": epocas_meta,
        "continuacao": continuacao,
        "checkpoint": dados_ckpt,
        "avaliacoes": "avaliacoes/",
    })


def atualizar_manifesto_avaliacao(modelo, pasta, status, epocas_concluidas, epocas_anteriores,
                                  epocas_etapa, epocas_meta, continuacao, metricas=None, status_avaliacao=None):
    """Cria ou atualiza o manifesto individual da etapa de treinamento."""
    caminho = contexto_treinamento.get("arquivo_avaliacao") if contexto_treinamento else None
    if caminho is None:
        caminho = caminho_avaliacao(modelo, pasta)

    dados = carregar_json(caminho)
    nomes_modelos = {"yolo": "YOLOv8s", "yolo_n": "YOLOv8n", "faster": "Faster R-CNN"}
    dados["experimento"] = {
        "modelo": nomes_modelos.get(modelo, modelo.upper()),
        "treinamento": pasta.name,
        "status": status,
        "atualizado_em": data_atual(),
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
        "dataset": DIR_DATASET.name,
        "continuacao": continuacao,
    }
    if modelo in ("yolo", "yolo_n"):
        dados["treinamento"]["variante"] = f"YOLOv8{args.yolo_variant}"
    if modelo == "faster":
        dados["treinamento"]["limite_imagens"] = args.limit

    dados.setdefault("avaliacao", {})
    if status_avaliacao is not None:
        dados["avaliacao"]["status"] = status_avaliacao
    if metricas is not None:
        dados["avaliacao"].update(metricas)

    ckpt_nome = "yolo_model.pt" if modelo in ("yolo", "yolo_n") else "faster_model.pth"
    ckpt = pasta / ckpt_nome
    dados["checkpoints"] = (
        [{"arquivo": f"../{pasta.name}/{ckpt_nome}", "tamanho_mb": round(ckpt.stat().st_size / (1024 * 1024), 2)}]
        if ckpt.is_file() else []
    )
    salvar_json(caminho, dados)


def definir_contexto(modelo, pasta, checkpoint_nome, epocas_concluidas, epocas_anteriores,
                     epocas_etapa, epocas_meta, continuacao, arquivo_avaliacao):
    """Armazena o estado atual do treinamento para tratar interrupções."""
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
        "arquivo_avaliacao": arquivo_avaliacao,
    }


def atualizar_progresso(epocas_concluidas):
    """Atualiza a contagem de épocas concluídas no contexto atual."""
    if contexto_treinamento is not None:
        contexto_treinamento["epocas_concluidas"] = epocas_concluidas


def registrar_status_final(status):
    """Atualiza os manifestos após interrupção ou erro."""
    if contexto_treinamento is None:
        return
    d = contexto_treinamento
    status_av = "Não realizada" if d["modelo"] == "faster" else "Pendente"
    atualizar_manifesto_avaliacao(
        d["modelo"], d["pasta"], status, d["epocas_concluidas"], d["epocas_anteriores"],
        d["epocas_etapa"], d["epocas_meta"], d["continuacao"], status_avaliacao=status_av,
    )
    atualizar_manifesto_principal(
        d["modelo"], d["pasta"], d["checkpoint_nome"], status,
        d["epocas_concluidas"], d["epocas_meta"], d["continuacao"],
    )


# ============================================================
# MONITORAMENTO DA GPU
# ============================================================

def _ler_temp_gpu():
    """Consulta a temperatura atual da GPU via nvidia-smi."""
    cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    return float(subprocess.check_output(cmd, text=True).strip().splitlines()[0])


def checar_temperatura():
    """Pausa o treinamento caso a GPU ultrapasse o limite térmico."""
    if device.type != "cuda" or args.temp_limit <= 0:
        return
    try:
        temp = _ler_temp_gpu()
        if temp >= args.temp_limit:
            limite = args.temp_limit - 6
            print(f"\nGPU a {temp:.0f}°C. Aguardando resfriamento...")
            while temp > limite:
                time.sleep(15)
                temp = _ler_temp_gpu()
            print(f"GPU resfriada: {temp:.0f}°C. Continuando treinamento.\n")
    except Exception:
        pass


def monitorar_batch(trainer):
    """Verifica a temperatura da GPU a cada 50 batches."""
    monitorar_batch.contador += 1
    if monitorar_batch.contador % 50 == 0:
        checar_temperatura()


monitorar_batch.contador = 0


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":
    try:
        data_yaml = validar_dados()
        if args.target in ("yolo", "yolo-n", "yolo-s"):
            from treinar_yolo import treinar_yolo
            treinar_yolo(data_yaml, sys.modules[__name__])
        else:
            from treinar_faster import treinar_faster
            treinar_faster(sys.modules[__name__])
    except KeyboardInterrupt:
        registrar_status_final("Interrompido")
        print("\nTreinamento interrompido. Os últimos checkpoints foram preservados.")
    except Exception:
        registrar_status_final("Erro")
        traceback.print_exc()
        print("\nOcorreu um erro durante o treinamento. Verifique o traceback acima.")
    finally:
        if DIR_TEMP.exists():
            shutil.rmtree(DIR_TEMP, ignore_errors=True)
