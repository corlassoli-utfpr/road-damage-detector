# Road Damage Detector

Projeto de detecção de danos em pavimentos rodoviários utilizando modelos de visão computacional. O objetivo é treinar, executar e comparar os resultados de **YOLOv8** e **Faster R-CNN** a partir do dataset RDD2022.

O projeto reúne os processos de preparação dos dados, treinamento dos modelos, gerenciamento de checkpoints e avaliação visual das detecções.

## Tecnologias utilizadas

- **Python** — linguagem principal do projeto.
- **PyTorch** — implementação e treinamento do Faster R-CNN.
- **Torchvision** — arquitetura Faster R-CNN com backbone ResNet-50 FPN.
- **Ultralytics** — treinamento e inferência do YOLOv8.
- **Pillow** — processamento e geração das imagens comparativas.
- **PyYAML** — leitura das configurações do dataset.
- **python-dotenv** — gerenciamento das configurações por variáveis de ambiente.

## Modelos

O projeto utiliza dois modelos de detecção de objetos:

| Modelo | Implementação | Finalidade |
|---|---|---|
| YOLOv8 | Ultralytics | Detecção de danos em pavimentos |
| Faster R-CNN | ResNet-50 FPN | Detecção de danos em pavimentos |

A comparação permite observar as diferenças entre as detecções realizadas pelos dois modelos sobre as mesmas imagens.

## Classes de danos

O projeto considera quatro categorias de danos do RDD2022:

| Código | Classe | Descrição |
|---|---|---|
| D00 | Rachadura longitudinal | Fissuras orientadas longitudinalmente à via. |
| D10 | Rachadura transversal | Fissuras orientadas transversalmente à via. |
| D20 | Rachadura tipo jacaré | Trincas interconectadas que formam padrões semelhantes a couro de jacaré. |
| D40 | Buraco | Cavidades e deformações no pavimento. |

## Estrutura do projeto

```text
road-damage-detector/
├── archive/
│   ├── colab/
│   ├── models/
│   │   ├── yolo/
│   │   └── faster/
│   └── records/
│
├── config/
│   └── data.yaml
│
├── dataset_rdd/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
│
├── imagens_teste/
│
├── modelos/
│   ├── yolo/
│   └── faster/
│
├── resultados/
│   └── comparacoes/
│
├── scripts/
│   ├── treinar.py
│   ├── testar_modelos.py
│   └── gerar_manifests.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Organização dos modelos

Cada treinamento possui seu próprio diretório, identificado pela data e horário de execução.

Exemplo:

```text
modelos/
├── yolo/
│   └── 2026-12-05_10-30-00/
│       ├── yolo_model.pt
│       └── manifest.txt
│
└── faster/
    └── 2026-12-05_11-00-00/
        ├── faster_model.pth
        └── manifest.txt
```

Essa organização mantém os pesos associados aos respectivos manifestos e permite preservar diferentes treinamentos sem sobrescrever os anteriores.

### Organização dos resultados

Cada execução de teste possui uma pasta própria:

```text
resultados/
└── comparacoes/
    └── 2026-12-05_14-30-00/
        ├── comparativo_imagem_01.jpg
        ├── comparativo_imagem_02.jpg
        └── manifest.txt
```

Os experimentos anteriores são preservados em `archive/`, separados dos arquivos utilizados na etapa atual do projeto.

## Instalação

### 1. Clonar o repositório

```bash
git clone https://github.com/corlassoli-utfpr/road-damage-detector.git

cd road-damage-detector
```

### 2. Criar um ambiente virtual

```bash
python -m venv .venv
```

No Windows:

```bash
.venv\Scripts\activate
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

Para execução com GPU NVIDIA, a instalação do PyTorch e do Torchvision deve ser compatível com a versão do CUDA disponível no ambiente.

### 4. Configurar as variáveis de ambiente

Crie uma cópia do arquivo de exemplo:

```bash
copy .env.example .env
```

No Windows, esse comando pode ser executado pelo terminal do projeto.

Edite o `.env` conforme as configurações desejadas.

Exemplo:

```dotenv
# Caminhos dos diretórios
DATASET_DIR=./dataset_rdd
TEST_IMAGES_DIR=./imagens_teste
MODELS_DIR=./modelos
RESULTS_DIR=./resultados

# Configurações de treinamento
EPOCHS=10
BATCH_SIZE=8
IMAGE_SIZE=640
DEVICE=auto
NUM_WORKERS=2
GPU_MEMORY_LIMIT=0.85
GPU_TEMP_LIMIT=76

# Configurações de teste
CONF_THRESHOLD=0.05
```

O arquivo `.env` contém configurações locais e não deve ser versionado. O `.env.example` serve como referência para a configuração do ambiente.

## Dataset

O projeto utiliza o dataset RDD2022, organizado em imagens e anotações no formato YOLO.

A estrutura esperada é:

```text
dataset_rdd/
├── train/
│   ├── images/
│   └── labels/
│
└── val/
    ├── images/
    └── labels/
```

Cada imagem deve possuir seu arquivo de anotação correspondente na pasta `labels`, utilizando o mesmo nome do arquivo de imagem e a extensão `.txt`.

As configurações do dataset são definidas em `config/data.yaml`.

## Treinamento

O treinamento é realizado pelo script `scripts/treinar.py`, que centraliza a execução dos dois modelos.

### YOLOv8

Para iniciar o treinamento:

```bash
python scripts/treinar.py yolo
```

### Faster R-CNN

Para iniciar o treinamento:

```bash
python scripts/treinar.py faster
```

As configurações de treinamento são obtidas a partir do arquivo `.env` e dos argumentos aceitos pelo script.

Por padrão, o treinamento utiliza os parâmetros configurados no ambiente, incluindo quantidade de épocas, tamanho do batch, resolução das imagens e dispositivo de execução.

### Retomada de treinamento

O script possui suporte à retomada de treinamentos a partir dos checkpoints disponíveis.

Para iniciar um treinamento novo, sem utilizar checkpoints anteriores, utilize:

```bash
python scripts/treinar.py yolo --novo
```

Ou:

```bash
python scripts/treinar.py faster --novo
```

Os checkpoints e manifestos são armazenados no diretório correspondente a cada modelo.

## Teste e comparação

O script `scripts/testar_modelos.py` realiza a inferência dos modelos sobre as imagens disponíveis em `imagens_teste/`.

Execute:

```bash
python scripts/testar_modelos.py
```

O processo realiza as seguintes operações:

1. Localiza os treinamentos disponíveis para YOLOv8 e Faster R-CNN.
2. Seleciona os checkpoints mais recentes de cada modelo.
3. Carrega os modelos para execução da inferência.
4. Processa as imagens disponíveis no diretório de teste.
5. Gera imagens comparativas com as detecções dos dois modelos.
6. Salva os resultados e o manifesto da execução em uma nova pasta.

Nas imagens comparativas, as detecções são apresentadas lado a lado, permitindo a inspeção visual dos resultados de cada modelo.

A confiança mínima das detecções é configurada por meio de `CONF_THRESHOLD`.

**Observação:** a comparação visual permite analisar o comportamento dos modelos, mas não substitui uma avaliação quantitativa com métricas de detecção, como precisão, revocação e mAP.

## Manifestos

Os manifestos registram informações relacionadas aos treinamentos e às execuções de teste.

- **Manifestos de treinamento:** armazenados junto aos respectivos checkpoints.
- **Manifestos de teste:** armazenados junto às imagens comparativas.
- **Geração de manifestos:** o script `scripts/gerar_manifests.py` pode ser utilizado para reconstruir os manifestos dos treinamentos existentes.

Para executar:

```bash
python scripts/gerar_manifests.py
```

O script de geração é uma ferramenta auxiliar de manutenção. Os manifestos dos novos treinamentos são produzidos pelo próprio processo de treinamento.

## Arquivamento

O diretório `archive/` mantém os experimentos e registros de etapas anteriores do projeto.

Sua organização separa:

- `models/`: pesos e registros de treinamentos anteriores.
- `records/`: resultados de testes e comparações anteriores.
- `colab/`: arquivos relacionados a experimentos realizados no Google Colab.

Os arquivos arquivados são mantidos separados dos diretórios utilizados pelos scripts da etapa atual.

## Observações

- Os diretórios de imagens do dataset, pesos e resultados gerados não são versionados pelo Git.
- Os arquivos `.pt` e `.pth` são ignorados pelo `.gitignore`.
- Os diretórios vazios necessários à organização do projeto são preservados por arquivos `.gitkeep`.
- Os resultados de cada execução são armazenados separadamente para evitar sobrescrita de experimentos anteriores.

## Licença

Consulte as condições de uso e distribuição do dataset RDD2022 antes de redistribuir seus dados ou anotações. A licença do dataset não deve ser confundida com a licença do código deste repositório.
