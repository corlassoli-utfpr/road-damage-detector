# Comparação dos modelos de detecção de danos em pavimentos — Etapa 2

## 1. Objetivo

Esta segunda etapa do projeto dá continuidade à avaliação comparativa iniciada na Etapa 1, expandindo os experimentos para incluir a variante **YOLOv8n (Nano)** ao lado do **YOLOv8s (Small)** e do **Faster R-CNN**, todos estendidos até **60 épocas de treinamento**.

Além da inclusão do terceiro modelo e do aumento no número de épocas, esta fase incorpora ajustes importantes no treinamento do Faster R-CNN — como a preservação do estado do otimizador nas retomadas — e registra uma nova bateria de avaliação quantitativa e qualitativa.

## 2. Dataset

Foi mantido o mesmo conjunto de dados **RDD2022** utilizado na Etapa 1, obtido via [Kaggle](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022) e preparado localmente.

As quatro classes de danos consideradas permaneceram inalteradas:

| Classe | Descrição |
|---|---|
| D00 | Trincas longitudinais |
| D10 | Trincas transversais |
| D20 | Trincas tipo jacaré |
| D40 | Buracos ou panelas |

A avaliação quantitativa utilizou exatamente o mesmo conjunto de validação da etapa anterior: **5.758 imagens** e **8.177 instâncias anotadas**. Também foram mantidas as **20 imagens externas de ruas de Londrina** para comparação visual qualitativa.

## 3. Modelos avaliados

Nesta etapa, três modelos foram comparados sob o mesmo protocolo:

### 3.1 YOLOv8n (Nano)

Variante mais compacta da família YOLOv8, adicionada nesta etapa conforme sugerido na continuidade dos experimentos da Etapa 1. Por possuir arquitetura reduzida (checkpoint de ~30,32 MB), busca oferecer menor custo computacional mantendo capacidade competitiva de detecção.

### 3.2 YOLOv8s (Small)

Variante intermediária já avaliada na Etapa 1, agora estendida de 40 para 60 épocas de treinamento.

### 3.3 Faster R-CNN

Detector em dois estágios já avaliado na Etapa 1, também estendido de 40 para 60 épocas, agora com preservação do estado do otimizador (`optimizer_state_dict`) nos checkpoints de retomada.

## 4. Treinamento dos modelos

Todos os três modelos concluíram **60 épocas de treinamento**, com imagens de entrada de 640 × 640 pixels.

| Configuração | YOLOv8n | YOLOv8s | Faster R-CNN |
|---|---|---|---|
| Épocas concluídas | 60 | 60 | 60 |
| Resolução | 640 × 640 | 640 × 640 | 640 × 640 |
| Checkpoint final | `modelos/yolo_n/2026-12-09_22-47-26/yolo_model.pt` | `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt` | `modelos/faster/2026-12-07_00-10-35/faster_model.pth` |
| Tamanho aproximado | 30,32 MB | 106,62 MB | 471,69 MB |

### 4.1 Evolução no processo de retomada do Faster R-CNN

Na Etapa 1, o checkpoint do Faster R-CNN armazenava apenas os pesos (`state_dict()`), fazendo com que o otimizador AdamW fosse recriado a cada retomada (checkpoint de 158,11 MB).

Nesta etapa, o script `scripts/treinar_faster.py` passou a salvar e restaurar também o `optimizer_state_dict`, elevando o tamanho do checkpoint para 471,69 MB, mas garantindo a continuidade do estado interno do otimizador entre as retomadas até a 60ª época.

## 5. Metodologia de avaliação

A avaliação comparativa final desta etapa manteve os mesmos parâmetros da Etapa 1 para garantir comparabilidade direta:

| Parâmetro | Configuração |
|---|---|
| Imagens de validação | 5.758 |
| Instâncias anotadas | 8.177 |
| Resolução de entrada | 640 × 640 |
| Dispositivo | `cuda` |
| Confiança para Precision e Recall | 0,05 |
| Confiança mínima para cálculo de AP | 0,001 |
| IoU para mAP50-95 | 0,50 a 0,95, com passo de 0,05 |

## 6. Resultados

### 6.1 Comparação geral (60 épocas)

| Métrica | YOLOv8n | YOLOv8s | Faster R-CNN |
|---|---:|---:|---:|
| Precision | 32,10% | **34,27%** | 23,72% |
| Recall | 68,62% | **69,77%** | 57,76% |
| mAP50 | 53,43% | **56,36%** | 39,45% |
| mAP50-95 | 25,43% | **26,85%** | 16,85% |
| Tempo médio por imagem | **32,67 ms** | 34,57 ms | 110,77 ms |
| FPS estimado | **30,61** | 28,92 | 9,03 |

O **YOLOv8s** manteve a liderança em todas as métricas de qualidade de detecção (Precision, Recall, mAP50 e mAP50-95), superando seus próprios resultados da Etapa 1 (onde obteve 33,12% de Precision e 54,87% de mAP50 com 40 épocas).

O **YOLOv8n** apresentou desempenho muito próximo ao do YOLOv8s (apenas ~2,93 pontos percentuais abaixo em mAP50), sendo o modelo mais rápido na inferência (32,67 ms por imagem, ~30,61 FPS) e com o menor arquivo de pesos (30,32 MB).

O **Faster R-CNN** apresentou aumento expressivo em Precision (de 8,62% na Etapa 1 para 23,72% na Etapa 2), reduzindo falsos positivos, embora com queda no Recall (de 74,93% para 57,76%) e no mAP50 (de 42,22% para 39,45%).

### 6.2 Resultados por classe (mAP50)

| Classe | YOLOv8n | YOLOv8s | Faster R-CNN |
|---|---:|---:|---:|
| D00 — Trinca longitudinal | 53,65% | **56,17%** | 42,87% |
| D10 — Trinca transversal | 53,10% | **56,07%** | 37,61% |
| D20 — Trinca tipo jacaré | 64,37% | **66,04%** | 48,47% |
| D40 — Buraco / panela | 42,59% | **47,14%** | 28,83% |

Assim como na Etapa 1, o **YOLOv8s** obteve o maior mAP50 em todas as classes. A classe **D20 (trinca tipo jacaré)** permaneceu com os melhores índices em todos os modelos, enquanto **D40 (buraco / panela)** continuou sendo a mais desafiadora.

### 6.3 Teste com imagens externas de Londrina

As mesmas 20 imagens externas de ruas de Londrina (`teste_001.jfif` a `teste_020.jfif`) foram processadas pelos três modelos para inspeção visual qualitativa, sem entrar no cálculo das métricas quantitativas.

## 7. Considerações sobre a evolução entre etapas

1. **YOLOv8s como referência de qualidade:** O treinamento até 60 épocas consolidou o YOLOv8s como o modelo de melhor equilíbrio entre precisão, cobertura e velocidade.
2. **Viabilidade do YOLOv8n:** O YOLOv8n mostrou-se uma alternativa altamente eficiente, entregando métricas próximas às do YOLOv8s com menos de um terço do tamanho de checkpoint (30,32 MB contra 106,62 MB) e menor latência.
3. **Comportamento do Faster R-CNN:** A preservação do estado do otimizador e a extensão para 60 épocas elevaram substancialmente a Precision do Faster R-CNN (mais que dobrando em relação à Etapa 1), mas o modelo seguiu atrás das variantes YOLO tanto em mAP quanto em velocidade de inferência (~9 FPS contra ~29–31 FPS).

## 8. Arquivos dos resultados

Os resultados completos da avaliação desta etapa estão disponíveis em:

`resultados/comparacoes/2026-12-15_09-19-40/`

Principais arquivos:

- `metricas.json`: métricas gerais, resultados por classe e configurações da avaliação.
- `metricas.csv`: resultados em formato tabular.
- `manifest.txt`: informações da execução e dos checkpoints utilizados.
- `comparacao_metricas.png`: comparação das métricas gerais.
- `comparacao_classes.png`: resultados por classe.
- `comparacao_velocidade.png`: comparação de velocidade.
- `comparativos_visuais/`: imagens com as detecções dos três modelos.

Checkpoints utilizados:

- YOLOv8n: `modelos/yolo_n/2026-12-09_22-47-26/yolo_model.pt`
- YOLOv8s: `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt`
- Faster R-CNN: `modelos/faster/2026-12-07_00-10-35/faster_model.pth`
