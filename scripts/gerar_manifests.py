"""
Gera ou atualiza os manifestos dos treinamentos existentes.

O manifesto principal fica na pasta do modelo.
Os manifestos individuais ficam em avaliacoes/, um para cada treinamento.

As informações já registradas pelo treinar.py são preservadas.
Caminhos absolutos do dataset são substituídos apenas pelo nome do diretório.
"""

import json
import datetime
from pathlib import Path

from dotenv import load_dotenv
import os


ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    caminho = Path(os.getenv(nome, padrao))
    return caminho if caminho.is_absolute() else ROOT / caminho


DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")


def data_atual():
    """Retorna a data e hora atual no formato ISO."""
    return datetime.datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


def normalizar_dataset(valor):
    """Retorna somente o nome do diretório do dataset."""

    if not valor:
        return None

    # Funciona tanto com caminhos do Windows quanto caminhos relativos.
    return Path(
        str(valor).replace("\\", "/").rstrip("/")
    ).name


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
    """Carrega um JSON existente ou retorna um dicionário vazio."""
    if not caminho.is_file():
        return {}

    try:
        with open(caminho, "r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)

        return dados if isinstance(dados, dict) else {}

    except (json.JSONDecodeError, OSError):
        print(f"Não foi possível ler: {caminho}")
        return {}


def obter_checkpoint(pasta, nome_checkpoint):
    """Obtém informações do checkpoint do treinamento."""

    checkpoint = pasta / nome_checkpoint

    if not checkpoint.is_file():
        return None

    tamanho = checkpoint.stat().st_size / (1024 * 1024)

    return {
        "arquivo": f"../{pasta.name}/{nome_checkpoint}",
        "tamanho_mb": round(tamanho, 2)
    }


def caminho_manifesto_avaliacao(pasta_modelo, pasta_treinamento):
    """Retorna o caminho do manifesto individual."""

    return (
        pasta_modelo
        / "avaliacoes"
        / f"{pasta_treinamento.name}.json"
    )


def atualizar_manifesto_treinamento(
    modelo,
    pasta_modelo,
    pasta_treinamento,
    nome_checkpoint
):
    """Atualiza o manifesto individual sem perder dados existentes."""

    checkpoint = obter_checkpoint(
        pasta_treinamento,
        nome_checkpoint
    )

    if checkpoint is None:
        return False

    manifesto = caminho_manifesto_avaliacao(
        pasta_modelo,
        pasta_treinamento
    )

    dados = carregar_json(manifesto)

    # Preserva as informações existentes.
    experimento = dados.get("experimento", {})
    treinamento = dados.get("treinamento", {})
    avaliacao = dados.get("avaliacao", {})

    # Preenche apenas informações básicas que estiverem ausentes.
    experimento.setdefault("modelo", modelo.upper())
    experimento.setdefault("treinamento", pasta_treinamento.name)
    experimento.setdefault("status", "Não informado")
    experimento["atualizado_em"] = data_atual()

    treinamento.setdefault("dataset", None)
    treinamento.setdefault("epocas", None)
    treinamento.setdefault("epocas_concluidas", None)
    treinamento.setdefault("batch_size", None)
    treinamento.setdefault("tamanho_imagem", None)
    treinamento.setdefault("dispositivo", None)
    treinamento.setdefault("workers", None)

    # Remove caminhos absolutos do dataset.
    treinamento["dataset"] = normalizar_dataset(
        treinamento.get("dataset")
    )

    avaliacao.setdefault("status", "Pendente")

    dados["experimento"] = experimento
    dados["treinamento"] = treinamento
    dados["avaliacao"] = avaliacao
    dados["checkpoints"] = [checkpoint]

    salvar_json(manifesto, dados)

    print(f"Manifesto individual atualizado: {manifesto}")

    # Atualiza também o manifesto histórico dentro da pasta do treinamento,
    # caso ele já exista. Não cria um arquivo novo desnecessariamente.
    manifesto_treinamento = pasta_treinamento / "manifest.json"

    if manifesto_treinamento.is_file():
        dados_historicos = carregar_json(manifesto_treinamento)

        treinamento_historico = dados_historicos.get(
            "treinamento", {}
        )

        if "dataset" in treinamento_historico:
            treinamento_historico["dataset"] = normalizar_dataset(
                treinamento_historico["dataset"]
            )

            dados_historicos["treinamento"] = treinamento_historico

            salvar_json(
                manifesto_treinamento,
                dados_historicos
            )

            print(
                f"Manifesto histórico atualizado: "
                f"{manifesto_treinamento}"
            )

    return True


def atualizar_manifesto_principal(
    modelo,
    pasta_modelo,
    treinamentos
):
    """Atualiza o manifesto principal com o treinamento mais recente."""

    if not treinamentos:
        print(f"Nenhum treinamento válido encontrado para {modelo}.")
        return

    pasta_treinamento = treinamentos[-1]

    manifesto_individual = caminho_manifesto_avaliacao(
        pasta_modelo,
        pasta_treinamento
    )

    dados_individuais = carregar_json(manifesto_individual)

    experimento = dados_individuais.get("experimento", {})
    treinamento = dados_individuais.get("treinamento", {})
    checkpoints = dados_individuais.get("checkpoints", [])

    manifesto = pasta_modelo / "manifest.json"

    dados = {
        "modelo": modelo.upper(),
        "status": experimento.get("status", "Não informado"),
        "atualizado_em": data_atual(),
        "ultimo_treinamento": pasta_treinamento.name,
        "epocas_concluidas": treinamento.get("epocas_concluidas"),
        "epocas_meta": treinamento.get("epocas"),
        "continuacao": treinamento.get("continuacao"),
        "checkpoint": checkpoints[0] if checkpoints else None,
        "avaliacoes": "avaliacoes/"
    }

    salvar_json(manifesto, dados)

    print(f"Manifesto principal atualizado: {manifesto}")


def gerar_manifestos(modelo, nome_checkpoint):
    """Atualiza os manifestos de todos os treinamentos encontrados."""

    pasta_modelo = DIR_MODELS / modelo

    if not pasta_modelo.is_dir():
        print(f"Nenhuma pasta encontrada para {modelo}.")
        return

    treinamentos = sorted(
        [
            pasta
            for pasta in pasta_modelo.iterdir()
            if pasta.is_dir()
            and pasta.name != "avaliacoes"
            and (pasta / nome_checkpoint).is_file()
        ],
        key=lambda pasta: pasta.name
    )

    if not treinamentos:
        print(f"Nenhum treinamento encontrado para {modelo}.")
        return

    treinamentos_validos = []

    for pasta in treinamentos:

        atualizado = atualizar_manifesto_treinamento(
            modelo,
            pasta_modelo,
            pasta,
            nome_checkpoint
        )

        if atualizado:
            treinamentos_validos.append(pasta)

    atualizar_manifesto_principal(
        modelo,
        pasta_modelo,
        treinamentos_validos
    )


def main():
    gerar_manifestos("yolo", "yolo_model.pt")
    gerar_manifestos("faster", "faster_model.pth")


if __name__ == "__main__":
    main()
