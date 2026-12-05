"""
Gera ou atualiza os manifestos dos treinamentos existentes.
Cada manifesto fica junto dos pesos correspondentes.
"""

import os
import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def caminho_env(nome, padrao):
    """Resolve caminhos relativos à raiz do projeto."""
    caminho = Path(os.getenv(nome, padrao))
    return caminho if caminho.is_absolute() else ROOT / caminho


DIR_MODELS = caminho_env("MODELS_DIR", "./modelos")


def gerar_manifestos(modelo, nome_checkpoint):
    """Atualiza o manifesto de cada treinamento encontrado."""
    pasta_modelo = DIR_MODELS / modelo

    if not pasta_modelo.is_dir():
        print(f"Nenhuma pasta de treinamento encontrada para {modelo}.")
        return

    treinamentos = sorted(
        [p for p in pasta_modelo.iterdir() if p.is_dir()]
    )

    if not treinamentos:
        print(f"Nenhum treinamento encontrado para {modelo}.")
        return

    for pasta in treinamentos:
        checkpoint = pasta / nome_checkpoint

        if not checkpoint.is_file():
            continue

        manifesto = pasta / "manifest.txt"
        tamanho = checkpoint.stat().st_size / (1024 * 1024)
        data = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(manifesto, "w", encoding="utf-8") as arquivo:
            arquivo.write(f"Modelo: {modelo.upper()}\n")
            arquivo.write(f"Treinamento: {pasta.name}\n")
            arquivo.write(f"Última atualização do manifesto: {data}\n")
            arquivo.write(f"Checkpoint: {nome_checkpoint}\n")
            arquivo.write(f"Tamanho: {tamanho:.1f} MB\n")

        print(f"Manifesto atualizado: {manifesto}")


def main():
    gerar_manifestos("yolo", "yolo_model.pt")
    gerar_manifestos("faster", "faster_model.pth")


if __name__ == "__main__":
    main()
