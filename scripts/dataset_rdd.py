"""Dataset RDD2022 com anotações no formato YOLO."""

import math
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class RDDDataset(Dataset):
    """Dataset PyTorch para imagens e anotações do RDD2022."""
    EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, limite, dir_dataset):
        """Inicializa o dataset filtrando imagens com rótulos válidos."""
        pasta_imagens = dir_dataset / "train" / "images"
        self.pasta_labels = dir_dataset / "train" / "labels"

        imagens = sorted(
            caminho for caminho in pasta_imagens.iterdir()
            if caminho.suffix.lower() in self.EXTENSOES
            and (self.pasta_labels / f"{caminho.stem}.txt").is_file()
        )

        if limite > 0:
            imagens = random.Random(42).sample(imagens, min(limite, len(imagens)))

        if not imagens:
            raise ValueError("Nenhuma imagem com anotação foi encontrada.")

        self.imagens = imagens

    def __len__(self):
        """Retorna a quantidade total de imagens no dataset."""
        return len(self.imagens)

    def __getitem__(self, indice):
        """Carrega uma imagem e converte suas caixas YOLO para xyxy."""
        caminho = self.imagens[indice]
        arquivo_label = self.pasta_labels / f"{caminho.stem}.txt"

        with Image.open(caminho) as original:
            imagem = original.convert("RGB")
            largura, altura = imagem.size
            tensor = TF.to_tensor(imagem)

        caixas, classes = [], []

        for linha in arquivo_label.read_text(encoding="utf-8").splitlines():
            partes = linha.split()
            if len(partes) < 5:
                continue

            try:
                classe, cx, cy, largura_box, altura_box = map(float, partes[:5])
            except ValueError:
                continue

            valores = (classe, cx, cy, largura_box, altura_box)
            if not all(math.isfinite(valor) for valor in valores):
                continue
            if not classe.is_integer() or not 0 <= classe <= 3:
                continue
            if largura_box <= 0 or altura_box <= 0:
                continue

            x1 = max(0, (cx - largura_box / 2) * largura)
            y1 = max(0, (cy - altura_box / 2) * altura)
            x2 = min(largura, (cx + largura_box / 2) * largura)
            y2 = min(altura, (cy + altura_box / 2) * altura)

            if x2 > x1 + 1 and y2 > y1 + 1:
                caixas.append([x1, y1, x2, y2])
                classes.append(int(classe) + 1)

        return tensor, {
            "boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(classes, dtype=torch.int64),
        }


def collate_fn(batch):
    """Agrupa amostras do DataLoader em tuplas de imagens e alvos."""
    return tuple(zip(*batch))
