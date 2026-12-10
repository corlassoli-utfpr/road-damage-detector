# Detecção de Danos em Pavimento (YOLOv8n, YOLOv8s e Faster R-CNN) - RDD2022

Projeto unificado para treinamento, gerenciamento de checkpoints e manifestos, comparação visual e avaliação quantitativa dos modelos **YOLOv8n**, **YOLOv8s** e **Faster R-CNN**, utilizando o dataset **RDD2022**.

---

## 📁 Estrutura do Projeto

```text
road-damage-detector/
├── README.md                   # Documentação principal
├── requirements.txt            # Dependências Python
├── Dockerfile                  # Imagem do ambiente de treinamento
├── docker-compose.yml          # Execução com suporte à GPU
├── .dockerignore               # Arquivos excluídos da imagem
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
│   ├── yolo/                   # YOLOv8s: checkpoints, avaliações e manifest.json
│   ├── yolo_n/                 # YOLOv8n: checkpoints, avaliações e manifest.json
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

## 🐳 Execução com Docker

O projeto também pode ser executado em um container Docker, mantendo as dependências isoladas do ambiente Python local. A configuração utiliza PyTorch com CUDA 12.4 e disponibiliza a GPU NVIDIA para o container.

### Requisitos

- Docker Desktop atualizado com integração WSL2 (Windows) ou Docker Engine (Linux).
- Docker Compose v2.30.0 ou superior.
- Driver NVIDIA compatível e suporte a GPU no Docker. No Windows, habilite a integração WSL2 no Docker Desktop; no Linux, configure o NVIDIA Container Toolkit.
- Dataset RDD2022 disponível localmente em `dataset_rdd/`.

A imagem base já inclui PyTorch e Torchvision compatíveis entre si. O processo de instalação adiciona as demais dependências sem reinstalar essas bibliotecas.

### Preparar e construir a imagem

Na raiz do projeto, copie o arquivo de configuração, caso ainda não tenha feito:

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux:

```bash
cp .env.example .env
```

Construa a imagem:

```bash
docker compose build
```

### Verificar o acesso à GPU

Antes de iniciar um treinamento, confirme que o container consegue acessar a GPU:

```bash
docker compose run --rm trainer -c "import torch; print('CUDA disponível:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU não detectada')"
```

Se CUDA não estiver disponível, verifique a configuração do driver NVIDIA e do Docker antes de iniciar os treinamentos.

### Executar os scripts

Os comandos são executados a partir da raiz do projeto, dentro do container:

Treinamento de teste do YOLOv8n:

```bash
docker compose run --rm trainer scripts/treinar.py yolo-n 2 2 --device cuda --workers 0
```

Treinamento de teste do YOLOv8s:

```bash
docker compose run --rm trainer scripts/treinar.py yolo-s 2 2 --device cuda --workers 0
```

Treinamento do Faster R-CNN:

```bash
docker compose run --rm trainer scripts/treinar.py faster 2 1 0 --device cuda --workers 0
```

Comparação dos três modelos:

```bash
docker compose run --rm trainer scripts/testar_modelos.py
```

Os exemplos acima são testes curtos. Para os treinamentos definitivos, substitua as épocas e os batches pelos valores planejados na seção de treinamento. Na GTX 1660 Ti com 6 GB de VRAM, comece com batches reduzidos e aumente somente se houver memória disponível.

### Persistência dos arquivos

O Docker Compose monta os diretórios locais no container:

| Diretório local | Uso no container |
| :--- | :--- |
| `dataset_rdd/` | Dataset, com gravação habilitada para permitir a criação dos arquivos de cache do treinamento. |
| `imagens_teste/` | Imagens da comparação visual, somente para leitura. |
| `modelos/` | Checkpoints e manifestos, com gravação habilitada. |
| `resultados/` | Gráficos, métricas e comparativos, com gravação habilitada. |

O dataset é montado com gravação habilitada porque o carregador do YOLO pode criar arquivos de cache junto aos rótulos. Os checkpoints e resultados permanecem nas pastas locais mesmo após o encerramento ou remoção do container. O container é criado novamente a cada comando com `--rm`, mas os dados montados não são apagados.

Para executar sem Docker, continue utilizando os comandos Python descritos nas seções seguintes.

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

### YOLOv8n e YOLOv8s

As variantes são armazenadas separadamente: `yolo` (ou `yolo-s`) utiliza YOLOv8s, enquanto `yolo-n` utiliza YOLOv8n. Isso evita misturar checkpoints e manifestos.

Treinar ou continuar o YOLOv8s até uma meta acumulada de 60 épocas:

```bash
python scripts/treinar.py yolo-s 60 8 --device cuda --temp-limit 76 --imgsz 640
```

Treinar ou continuar o YOLOv8n até uma meta acumulada de 60 épocas:

```bash
python scripts/treinar.py yolo-n 60 8 --device cuda --temp-limit 76 --imgsz 640
```

Iniciar um novo treinamento da variante selecionada do zero:

```bash
python scripts/treinar.py yolo-n 60 8 --device cuda --novo
```

O comando antigo `python scripts/treinar.py yolo ...` continua funcionando como atalho para YOLOv8s.

### Faster R-CNN

Treinar ou continuar o Faster R-CNN até uma meta acumulada de 60 épocas, usando todas as imagens de treino:

```bash
python scripts/treinar.py faster 60 2 0 --device cuda
```

Para limitar a quantidade de imagens utilizadas, substitua o último argumento `0` pelo limite desejado. Por exemplo, `6000` utiliza até 6.000 imagens.

### Argumentos do treinamento

A ordem dos argumentos posicionais é:

```text
python scripts/treinar.py [modelo] [epocas] [batch] [limite_imagens]
```

- `modelo`: `yolo`, `yolo-s`, `yolo-n` ou `faster` (padrão: `yolo`; `yolo` e `yolo-s` selecionam YOLOv8s).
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

O script localiza automaticamente o checkpoint mais recente de cada modelo em `MODELS_DIR`. Portanto, é necessário que existam pesos treinados para YOLOv8n, YOLOv8s e Faster R-CNN.

A comparação gera uma imagem visual com três painéis, além de gráficos, arquivos JSON/CSV e um manifesto que registra os três checkpoints utilizados.

A execução realiza duas etapas:

1. **Comparação visual:** processa as imagens de `imagens_teste/` e gera imagens lado a lado, com três painéis: YOLOv8n, YOLOv8s e Faster R-CNN.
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

- `comparativos_visuais/`: imagens com as detecções dos três modelos lado a lado.
- `comparacao_metricas.png`: comparação das métricas gerais.
- `comparacao_classes.png`: comparação de mAP por classe.
- `comparacao_velocidade.png`: comparação de tempo médio e FPS.
- `metricas.json`: resultados completos e configurações utilizadas.
- `metricas.csv`: métricas gerais e por classe, além de tempo médio e FPS.
- `manifest.txt`: informações da execução, pesos utilizados e imagens da comparação visual.

---

## 📊 Modelos atualmente registrados

Os manifestos do repositório registram os seguintes treinamentos anteriores a esta nova etapa:

| Modelo | Checkpoint | Épocas concluídas | Status |
| :--- | :--- | :---: | :---: |
| **YOLOv8s** | `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt` (106,62 MB) | 40 / 40 | Concluído |
| **Faster R-CNN** | `modelos/faster/2026-12-07_00-10-35/faster_model.pth` (158,11 MB) | 40 / 40 | Concluído |

Os pesos não são versionados no GitHub devido ao tamanho dos arquivos. Os caminhos acima identificam os checkpoints utilizados na avaliação final e registrados nos manifestos.

---

## 📈 Resultados da comparação final

A comparação registrada abaixo foi realizada em **09/12/2026**, antes da inclusão do YOLOv8n. Os próximos experimentos serão comparados entre YOLOv8n, YOLOv8s e Faster R-CNN após a conclusão dos novos treinamentos.

A avaliação quantitativa utilizou **5.758 imagens de validação**, contendo **8.177 instâncias anotadas**. Para a comparação visual, foram processadas 20 imagens. Ambos os modelos foram avaliados com imagens de tamanho 640 × 640, utilizando CUDA.

### Métricas gerais

| Métrica | YOLOv8s | Faster R-CNN |
| :--- | :---: | :---: |
| Precision | **33,12%** | 8,62% |
| Recall | 69,67% | **74,93%** |
| mAP50 | **54,87%** | 42,22% |
| mAP50-95 | **26,04%** | 17,92% |
| Tempo médio por imagem | **31,68 ms** | 107,71 ms |
| FPS estimado | **31,56** | 9,28 |

O YOLOv8s apresentou maior Precision, mAP50 e mAP50-95, além de uma inferência aproximadamente 3,4 vezes mais rápida. O Faster R-CNN obteve Recall ligeiramente superior, indicando que identificou uma parcela maior das instâncias anotadas, mas apresentou Precision consideravelmente menor, sugerindo uma quantidade maior de falsos positivos.

### Resultados por classe

A tabela apresenta o mAP50 obtido para cada classe:

| Classe | YOLOv8s | Faster R-CNN |
| :--- | :---: | :---: |
| D00 — Trinca longitudinal | **54,61%** | 45,24% |
| D10 — Trinca transversal | **54,16%** | 40,50% |
| D20 — Trinca tipo jacaré | **64,31%** | 51,33% |
| D40 — Buraco / panela | **46,41%** | 31,80% |

O YOLOv8s apresentou mAP50 superior nas quatro classes. D20 obteve os melhores resultados para ambos os modelos, enquanto D40 apresentou os menores valores de mAP50.

### Configuração da avaliação

- Dispositivo: CUDA.
- Tamanho das imagens: 640 × 640.
- Confiança para Precision e Recall: 0,05.
- Confiança mínima para cálculo de AP: 0,001.
- IoU para Precision e Recall: 0,50.
- IoU para mAP50-95: de 0,50 a 0,95, em intervalos de 0,05.
- Imagens para comparação visual: 20.
- Imagens para avaliação quantitativa: 5.758.

Os tempos de inferência e FPS são valores observados na execução de comparação e devem ser interpretados como estimativas experimentais, não como um benchmark universal. As métricas foram calculadas pela implementação deste projeto, podendo diferir de avaliações realizadas por outras ferramentas ou protocolos.

### Arquivos da avaliação final

Todos os arquivos estão disponíveis em `resultados/comparacoes/2026-12-09_10-08-37/`:

- `metricas.json`: métricas gerais, resultados por classe e configuração da avaliação.
- `metricas.csv`: métricas em formato tabular.
- `manifest.txt`: informações da execução, checkpoints utilizados e imagens processadas.
- `comparacao_metricas.png`: gráfico das métricas gerais.
- `comparacao_classes.png`: gráfico de mAP por classe.
- `comparacao_velocidade.png`: gráfico de velocidade.
- `comparativos_visuais/`: imagens com as detecções dos três modelos lado a lado.

### Considerações sobre o treinamento

Ambos os modelos concluíram 40 épocas, mas as condições de treinamento não foram idênticas em todas as etapas. O YOLOv8s foi treinado em duas etapas de 20 épocas. O Faster R-CNN passou por etapas com diferentes limites de imagens: 6.000 imagens nas 20 épocas iniciais, 10.000 nas 4 épocas seguintes, 6.000 nas 9 seguintes, 15.000 nas 6 seguintes e, por fim, todas as imagens disponíveis na última época.

Nas continuações do Faster R-CNN, os pesos do modelo foram carregados, mas o estado interno do otimizador não foi preservado: um novo otimizador AdamW foi criado em cada etapa. Essas diferenças devem ser consideradas ao interpretar a comparação. Portanto, os resultados representam o desempenho dos treinamentos realizados neste projeto, e não uma comparação sob condições de treinamento rigorosamente idênticas.

### Conclusão

Considerando conjuntamente Precision, Recall, mAP50, mAP50-95 e velocidade de inferência, o YOLOv8s apresentou o melhor desempenho geral nesta avaliação. O Faster R-CNN obteve Recall superior, mas sua Precision mais baixa indica maior ocorrência de falsos positivos. Para a proposta deste projeto, o YOLOv8s demonstrou ser a alternativa mais adequada entre os dois modelos avaliados.

---

## 📋 Checkpoints e manifestos

Cada modelo possui um `manifest.json` principal em sua pasta, além dos registros individuais em `avaliacoes/`.

Os manifestos registram informações como modelo, status do treinamento, datas, épocas concluídas, configurações, checkpoint e, quando disponíveis, métricas de validação. Os registros individuais preservam as informações das etapas de treinamento e avaliação.

Para reconstruir os manifestos principais com base nos registros individuais disponíveis, execute:

```bash
python scripts/gerar_manifests.py
```

Esse comando atualiza os manifestos principais de YOLOv8n, YOLOv8s e Faster R-CNN. Ele não realiza treinamento nem avaliação dos modelos.
