"""Reconstrói os manifestos principais a partir dos registros de avaliação."""

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODELS_DIR = Path(os.getenv("MODELS_DIR", "./modelos"))
if not MODELS_DIR.is_absolute():
    MODELS_DIR = ROOT / MODELS_DIR

MODELOS = {
    "yolo": "yolo_model.pt",
    "yolo_n": "yolo_model.pt",
    "faster": "faster_model.pth",
}

NOMES_MODELOS = {"yolo": "YOLOv8s", "yolo_n": "YOLOv8n", "faster": "Faster R-CNN"}


def carregar_json(caminho):
    """Lê um manifesto ou retorna um dicionário vazio."""
    try:
        with caminho.open(encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
        return dados if isinstance(dados, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def salvar_json(caminho, dados):
    """Salva um dicionário em arquivo JSON formatado."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, ensure_ascii=False, indent=4)


def listar_avaliacoes(pasta_modelo, nome_treinamento):
    """Retorna os manifestos individuais em ordem de etapa."""
    pasta = pasta_modelo / "avaliacoes"
    if not pasta.is_dir():
        return []

    arquivos = []
    prefixo = f"{nome_treinamento}_e"

    for arquivo in pasta.glob(f"{nome_treinamento}*.json"):
        nome = arquivo.stem
        if nome == nome_treinamento:
            arquivos.append((1, arquivo))
        elif nome.startswith(prefixo) and nome[len(prefixo):].isdigit():
            arquivos.append((int(nome[len(prefixo):]), arquivo))

    return sorted(arquivos, key=lambda item: item[0])


def atualizar_manifesto(modelo, nome_checkpoint):
    """Atualiza o manifest.json principal com base na última avaliação."""
    pasta_modelo = MODELS_DIR / modelo
    if not pasta_modelo.is_dir():
        print(f"Pasta não encontrada: {pasta_modelo}")
        return

    treinamentos = sorted(
        pasta for pasta in pasta_modelo.iterdir()
        if pasta.is_dir()
        and (pasta / nome_checkpoint).is_file()
        and listar_avaliacoes(pasta_modelo, pasta.name)
    )

    if not treinamentos:
        print(f"Nenhum treinamento com manifesto encontrado para {modelo}.")
        return

    treinamento = treinamentos[-1]
    avaliacoes = listar_avaliacoes(pasta_modelo, treinamento.name)
    manifesto_individual = avaliacoes[-1][1]
    dados = carregar_json(manifesto_individual)

    if not dados:
        print(f"Manifesto inválido ou vazio: {manifesto_individual}")
        return

    experimento = dados.get("experimento", {})
    configuracao = dados.get("treinamento", {})
    checkpoints = dados.get("checkpoints", [])

    salvar_json(pasta_modelo / "manifest.json", {
        "modelo": NOMES_MODELOS.get(modelo, modelo.upper()),
        "status": experimento.get("status", "Não informado"),
        "atualizado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ultimo_treinamento": treinamento.name,
        "epocas_concluidas": configuracao.get("epocas_concluidas"),
        "epocas_meta": configuracao.get("epocas"),
        "continuacao": configuracao.get("continuacao"),
        "checkpoint": checkpoints[0] if checkpoints else None,
        "ultima_avaliacao": f"avaliacoes/{manifesto_individual.name}",
        "avaliacoes": "avaliacoes/",
    })

    print(f"Manifesto atualizado: {pasta_modelo / 'manifest.json'}")


def main():
    """Executa a atualização dos manifestos de todos os modelos."""
    for modelo, checkpoint in MODELOS.items():
        atualizar_manifesto(modelo, checkpoint)


if __name__ == "__main__":
    main()
