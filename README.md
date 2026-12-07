# Detecção de Danos em Pavimento (YOLOv8 vs Faster R-CNN) - RDD2022

Projeto unificado para treinamento, gerenciamento de checkpoints/manifestos e avaliação comparativa (visual e quantitativa) entre **YOLOv8** e **Faster R-CNN** utilizando o dataset de danos em pavimento (**RDD2022**).

---

## 📁 Estrutura do Projeto

```text
road-damage-detector/
├── README.md                   # Documentação principal do projeto
├── requirements.txt            # Dependências do projeto
├── .env.example                # Modelo de variáveis de ambiente (copiar para .env)
├── .gitignore                  # Regras de exclusão do Git
├── scripts/                    # Scripts Python modularizados e comentados
│   ├── treinar.py              # Orquestrador de treino, manifestos e controle térmico da GPU
│   ├── treinar_yolo.py         # Rotina de treinamento e extração de métricas do YOLOv8
│   ├── treinar_faster.py       # Rotina de treinamento do Faster R-CNN
│   ├── dataset_rdd.py          # Dataset PyTorch para leitura e conversão de rótulos RDD2022
│   ├── testar_modelos.py       # Comparação visual lado a lado e avaliação quantitativa (mAP/FPS)
│   └── gerar_manifests.py      # Reconstrução dos manifestos principais a partir das avaliações
├── modelos/
│   ├── yolo/                   # Treinos, checkpoints (yolo_model.pt), avaliacoes/ e manifest.json
│   └── faster/                 # Treinos, checkpoints (faster_model.pth), avaliacoes/ e manifest.json
├── imagens_teste/              # Imagens exclusivas para comparação visual
├── resultados/comparacoes/     # Saídas das execuções (gráficos, metricas.json/csv, comparativos)
├── arquivo/                    # Dados históricos de execuções anteriores
└── dataset_rdd/                # Dataset RDD2022 (data.yaml e imagens de treino/validação)
```

---

## ⚙️ Instalação e Configuração

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/corlassoli-utfpr/road-damage-detector.git
   cd road-damage-detector
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure as variáveis de ambiente (opcional):**
   Copie `.env.example` para `.env` para personalizar caminhos padrão, dispositivo (`auto`, `cpu`, `cuda`), tamanho de imagem, batch size e limite térmico da GPU.

---

## 🏷️ Classes de Danos (RDD2022)

Os modelos detectam 4 categorias de danos viários (a classe original `3 - Other Corruption` foi descartada e `D40` foi remapeada para `3` no formato YOLO; no Faster R-CNN os IDs são deslocados em `+1` pois `0` representa o fundo):

| Código | Nome da Classe | Descrição |
| :---: | :--- | :--- |
| **D00** | Trinca Longitudinal | Fissuras paralelas ao sentido da via |
| **D10** | Trinca Transversal | Fissuras perpendiculares ao fluxo de tráfego |
| **D20** | Trinca Tipo Jacaré | Trincas interconectadas em bloco (fadiga do asfalto) |
| **D40** | Buraco / Panela | Cavidades e desagregação do pavimento |

---

## 🚀 Como Treinar os Modelos

Execute os comandos a partir da raiz do repositório. Os checkpoints são salvos a cada época e os manifestos em `modelos/<modelo>/` são atualizados automaticamente.

### 1. YOLOv8
```bash
# Treinar ou retomar até a meta de 20 épocas (com proteção térmica da GPU):
python scripts/treinar.py yolo 20 8 --device cuda --temp-limit 76 --imgsz 640

# Iniciar um novo treinamento do zero:
python scripts/treinar.py yolo 20 8 --device cuda --novo
```

### 2. Faster R-CNN
```bash
# Treinar ou retomar até a meta de 20 épocas (0 = usar todas as imagens):
python scripts/treinar.py faster 20 2 0 --device cuda
```

---

## 🔍 Como Testar e Comparar os Modelos

Para executar a comparação visual nas imagens de `imagens_teste/` e a avaliação quantitativa no conjunto de validação (`dataset_rdd/val/`):

```bash
python scripts/testar_modelos.py
```

Cada execução cria uma pasta exclusiva com data/hora em `resultados/comparacoes/` contendo:
- `comparativos_visuais/`: imagens lado a lado (**YOLOv8** em vermelho à esquerda, **Faster R-CNN** em azul à direita);
- `comparacao_metricas.png`, `comparacao_classes.png` e `comparacao_velocidade.png`;
- `metricas.json`, `metricas.csv` (`Precision`, `Recall`, `mAP50`, `mAP50-95`, tempo médio em ms e `FPS`) e `manifest.txt`.

---

## 📊 Modelos Atuais Registrados

| Modelo | Checkpoint Mais Recente | Épocas Concluídas | Status |
| :--- | :--- | :---: | :---: |
| **YOLOv8s** | `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt` (106.62 MB) | 20 / 20 | Concluído |
| **Faster R-CNN** | `modelos/faster/2026-12-07_00-10-35/faster_model.pth` (158.11 MB) | 20 / 20 | Concluído |

---

## 📋 Reconstruir Manifestos

Para regenerar `manifest.json` de cada modelo a partir das avaliações salvas em `avaliacoes/`:

```bash
python scripts/gerar_manifests.py
```
