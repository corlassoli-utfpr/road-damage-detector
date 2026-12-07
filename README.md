# Detecção de Danos em Pavimento (YOLOv8 vs Faster R-CNN) - RDD2022

Projeto unificado para treinamento, gerenciamento de checkpoints e manifestos, comparação visual e avaliação quantitativa dos modelos **YOLOv8** e **Faster R-CNN**, utilizando o dataset **RDD2022**.

---

## 📁 Estrutura do Projeto

```text
road-damage-detector/
├── README.md                   # Documentação principal
├── requirements.txt            # Dependências Python
├── .env.example                # Exemplo de configuração
├── .gitignore
├── scripts/
│   ├── treinar.py              # Orquestra o treinamento dos modelos
│   ├── treinar_yolo.py         # Treinamento e validação do YOLOv8
│   ├── treinar_faster.py       # Treinamento do Faster R-CNN
│   ├── dataset_rdd.py          # Leitura e conversão dos rótulos RDD2022
│   ├── testar_modelos.py       # Comparação visual e avaliação quantitativa
│   └── gerar_manifests.py      # Reconstrói os manifestos principais
├── modelos/
│   ├── yolo/                   # Checkpoints, avaliações e manifest.json
│   └── faster/                 # Checkpoints, avaliações e manifest.json
├── imagens_teste/              # Imagens usadas na comparação visual
├── resultados/
│   └── comparacoes/            # Resultados das avaliações
├── arquivo/                    # Dados históricos de execuções anteriores
└── dataset_rdd/                # Dataset RDD2022 (não incluído no repositório)
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    └── val/
        ├── images/
        └── labels/
```

Os pesos dos modelos e o dataset não precisam ser versionados junto com o código. Garanta que estejam disponíveis localmente nos caminhos configurados antes de executar os scripts.

---

## ⚙️ Instalação e configuração

### 1. Clonar o repositório

```bash
git clone https://github.com/corlassoli-utfpr/road-damage-detector.git
cd road-damage-detector
```

### 2. Criar e ativar um ambiente virtual (recomendado)

No Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

No Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

O PyTorch e o Torchvision precisam ser compatíveis com o ambiente e com a versão do CUDA instalada. Se quiser utilizar a GPU, instale a versão adequada dessas bibliotecas seguindo as instruções oficiais do PyTorch. Com CUDA indisponível, os scripts podem ser executados em CPU, selecionando `DEVICE=cpu`.

### 4. Configurar o arquivo .env

O arquivo `.env.example` contém as configurações disponíveis. Copie-o para um arquivo chamado `.env` na raiz do projeto e ajuste os valores conforme necessário.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux:

```bash
cp .env.example .env
```

O arquivo `.env` é opcional: quando não existir, os scripts utilizarão os valores padrão definidos no código. Não coloque senhas ou informações sensíveis no `.env.example` nem versione seu arquivo `.env`.

### Variáveis de ambiente

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `DATASET_DIR` | `./dataset_rdd` | Diretório do dataset RDD2022. |
| `TEST_IMAGES_DIR` | `./imagens_teste` | Diretório das imagens para comparação visual. |
| `MODELS_DIR` | `./modelos` | Diretório dos checkpoints e manifestos. |
| `RESULTS_DIR` | `./resultados` | Diretório onde os resultados são salvos. |
| `EPOCHS` | `10` | Meta padrão de épocas de treinamento. |
| `BATCH_SIZE` | `8` | Tamanho padrão do batch. |
| `IMAGE_SIZE` | `640` | Tamanho de imagem usado no treinamento e teste. |
| `DEVICE` | `auto` | Dispositivo: `auto`, `cpu` ou `cuda`. |
| `NUM_WORKERS` | `2` | Quantidade de processos usados pelo carregador de dados. |
| `GPU_MEMORY_LIMIT` | `0.85` | Fração máxima da memória da GPU reservada pelo processo (de 0 a 1). |
| `GPU_TEMP_LIMIT` | `76` | Limite de temperatura da GPU em °C; valor menor ou igual a 0 desativa a pausa térmica. |
| `FASTER_IMAGE_LIMIT` | `0` | Limite de imagens do Faster R-CNN por treinamento; `0` utiliza todas. |
| `CONF_THRESHOLD` | `0.05` | Confiança mínima usada na comparação visual e em Precision/Recall. |

Os caminhos relativos são resolvidos a partir da raiz do projeto. Os argumentos informados na linha de comando substituem os valores correspondentes do `.env`.

### Estrutura esperada do dataset

O dataset deve estar organizado com imagens e rótulos no formato YOLO:

```text
dataset_rdd/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

O arquivo `data.yaml` deve definir o caminho do dataset, os diretórios de treino e validação e as quatro classes utilizadas:

```yaml
path: ../dataset_rdd
train: train/images
val: val/images
names:
  0: D00
  1: D10
  2: D20
  3: D40
```

Durante o treinamento, o script gera uma configuração temporária com o caminho absoluto do dataset.

---

## 🏷️ Classes de danos (RDD2022)

O projeto utiliza quatro classes. A classe original `Other Corruption` é descartada, e as classes selecionadas são representadas por IDs de 0 a 3 no formato YOLO. No Faster R-CNN, os IDs são deslocados em +1, pois o índice 0 é reservado ao fundo.

| Código | Nome | Descrição |
| :---: | :--- | :--- |
| **D00** | Trinca longitudinal | Fissuras paralelas ao sentido da via. |
| **D10** | Trinca transversal | Fissuras perpendiculares ao fluxo de tráfego. |
| **D20** | Trinca tipo jacaré | Trincas interconectadas, geralmente associadas à fadiga do pavimento. |
| **D40** | Buraco / panela | Cavidades e desagregação do pavimento. |

---

## 🚀 Treinamento dos modelos

Execute os comandos a partir da raiz do repositório. O script principal é `scripts/treinar.py`, que seleciona o modelo, configura o dispositivo e gerencia checkpoints e manifestos.

Os checkpoints são salvos durante o treinamento. Quando um treinamento anterior é encontrado, o script pode retomá-lo ou continuar a partir dos pesos existentes, conforme o estado salvo e a meta de épocas solicitada.

### YOLOv8

Treinar ou continuar até uma meta acumulada de 20 épocas:

```bash
python scripts/treinar.py yolo 20 8 --device cuda --temp-limit 76 --imgsz 640
```

Iniciar um novo treinamento do zero:

```bash
python scripts/treinar.py yolo 20 8 --device cuda --novo
```

### Faster R-CNN

Treinar ou continuar até uma meta acumulada de 20 épocas, usando todas as imagens de treino:

```bash
python scripts/treinar.py faster 20 2 0 --device cuda
```

Para limitar a quantidade de imagens utilizadas, substitua o último argumento `0` pelo limite desejado. Por exemplo, `6000` utiliza até 6.000 imagens.

### Argumentos do treinamento

A ordem dos argumentos posicionais é:

```text
python scripts/treinar.py [modelo] [epocas] [batch] [limite_imagens]
```

- `modelo`: `yolo` ou `faster` (padrão: `yolo`).
- `epocas`: meta total de épocas desejada.
- `batch`: quantidade de imagens por batch.
- `limite_imagens`: limite de imagens do Faster R-CNN; `0` utiliza todas.

Opções adicionais:

| Opção | Descrição |
| :--- | :--- |
| `--device auto/cpu/cuda` | Seleciona o dispositivo de execução. |
| `--imgsz` | Define o tamanho das imagens. |
| `--workers` | Define a quantidade de workers do carregador de dados. |
| `--gpu-frac` | Define a fração máxima de memória da GPU utilizada pelo processo. |
| `--temp-limit` | Define o limite térmico da GPU em °C; o treinamento aguarda a temperatura baixar quando o limite é atingido. |
| `--novo` | Inicia um novo treinamento, sem reutilizar o checkpoint anterior. |

O monitoramento térmico depende da disponibilidade do comando `nvidia-smi` e só é aplicado quando o treinamento utiliza CUDA.

---

## 🔍 Comparação visual e avaliação quantitativa

Antes de executar o teste, coloque pelo menos uma imagem compatível na pasta definida por `TEST_IMAGES_DIR` (por padrão, `imagens_teste/`). Essa pasta é utilizada para gerar as imagens comparativas. Se estiver vazia, o script encerra sem executar a avaliação.

Execute:

```bash
python scripts/testar_modelos.py
```

O script localiza automaticamente o checkpoint mais recente de cada modelo em `MODELS_DIR`. Portanto, é necessário que existam pesos treinados para YOLOv8 e Faster R-CNN.

A execução realiza duas etapas:

1. **Comparação visual:** processa as imagens de `imagens_teste/` e gera imagens lado a lado, com as detecções do YOLOv8 à esquerda e as do Faster R-CNN à direita.
2. **Avaliação quantitativa:** utiliza todas as imagens e anotações de `dataset_rdd/val/images` e `dataset_rdd/val/labels`, independentemente da quantidade de imagens da pasta de teste visual.

### Métricas calculadas

- **Precision:** proporção de detecções positivas que correspondem a objetos reais.
- **Recall:** proporção de objetos reais que foram detectados.
- **AP (Average Precision):** área sob a curva Precision-Recall para uma classe e um limiar de IoU.
- **mAP50:** média da AP das classes com IoU igual a 0.50.
- **mAP50-95:** média da AP das classes nos limiares de IoU de 0.50 a 0.95, em intervalos de 0.05.
- **Tempo médio:** tempo médio de inferência por imagem, em milissegundos.
- **FPS:** quantidade estimada de imagens processadas por segundo, com base no tempo médio de inferência.

Na implementação atual, Precision e Recall utilizam o limiar de confiança definido por `CONF_THRESHOLD` (padrão 0.05) e IoU de 0.50. Para o cálculo de AP, o script utiliza confiança mínima de 0.001 e interpolação em 101 pontos da curva Precision-Recall. Assim, os valores são calculados pelo próprio script e podem diferir de resultados produzidos por outras ferramentas ou protocolos de avaliação.

### Arquivos gerados

Cada execução cria uma pasta exclusiva em `resultados/comparacoes/`, identificada pela data e hora, contendo:

- `comparativos_visuais/`: imagens com as detecções dos dois modelos lado a lado.
- `comparacao_metricas.png`: comparação das métricas gerais.
- `comparacao_classes.png`: comparação de mAP por classe.
- `comparacao_velocidade.png`: comparação de tempo médio e FPS.
- `metricas.json`: resultados completos e configurações utilizadas.
- `metricas.csv`: métricas gerais e por classe, além de tempo médio e FPS.
- `manifest.txt`: informações da execução, pesos utilizados e imagens da comparação visual.

---

## 📊 Modelos atualmente registrados

Os manifestos do repositório registram os seguintes treinamentos:

| Modelo | Checkpoint | Épocas concluídas | Status |
| :--- | :--- | :---: | :---: |
| **YOLOv8s** | `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt` (106,62 MB) | 20 / 20 | Concluído |
| **Faster R-CNN** | `modelos/faster/2026-12-07_00-10-35/faster_model.pth` (158,11 MB) | 20 / 20 | Concluído |

Os caminhos e valores acima representam os registros presentes no momento desta atualização. Novos treinamentos podem alterar o checkpoint mais recente.

---

## 📋 Checkpoints e manifestos

Cada modelo possui um `manifest.json` principal em sua pasta, além dos registros individuais em `avaliacoes/`.

Os manifestos registram informações como modelo, status do treinamento, datas, épocas concluídas, configurações, checkpoint e, quando disponíveis, métricas de validação. Os registros individuais preservam as informações das etapas de treinamento e avaliação.

Para reconstruir os manifestos principais com base nos registros individuais disponíveis, execute:

```bash
python scripts/gerar_manifests.py
```

Esse comando atualiza os manifestos principais de YOLOv8 e Faster R-CNN. Ele não realiza treinamento nem avaliação dos modelos.
