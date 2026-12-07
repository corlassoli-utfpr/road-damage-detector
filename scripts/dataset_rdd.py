"""Dataset RDD2022 com anotações no formato YOLO."""

import math
import random

import torch
from PIL import Image
from torch.utils.data import Dataset


class RDDDataset(Dataset):
    EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, limite, dir_dataset):
        pasta_imagens = dir_dataset / "train" / "images"
        self.pasta_labels = dir_dataset / "train" / "labels"
        imagens = [
            p for p in pasta_imagens.iterdir()
            if p.suffix.lower() in self.EXTENSOES
            and (self.pasta_labels / f"{p.stem}.txt").is_file()
        ]
        imagens.sort()
        random.seed(42)
        self.imagens = (
            random.sample(imagens, min(limite, len(imagens)))
            if limite > 0 else imagens
        )
        if not self.imagens:
            raise ValueError("Nenhuma imagem com anotação foi encontrada.")

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, indice):
        import torchvision.transforms.functional as TF

        caminho = self.imagens[indice]
        with Image.open(caminho) as imagem:
            imagem = imagem.convert("RGB")
            largura, altura = imagem.size
            tensor = TF.to_tensor(imagem)

        caixas, classes = [], []
        arquivo_label = self.pasta_labels / f"{caminho.stem}.txt"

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

        alvo = {
            "boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(classes, dtype=torch.int64),
        }
        return tensor, alvo


def collate_fn(batch):
    return tuple(zip(*batch))
