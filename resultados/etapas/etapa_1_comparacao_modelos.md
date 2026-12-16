# Comparação dos modelos de detecção de danos em pavimentos

## 1. Objetivo

Esta etapa do projeto teve como objetivo treinar e comparar dois modelos de detecção de danos em pavimentos rodoviários: YOLOv8s e Faster R-CNN.

A comparação considera a qualidade das detecções, a velocidade de processamento e as características dos treinamentos. A intenção é registrar os resultados obtidos e compreender as vantagens e limitações observadas em cada abordagem, sem estabelecer uma escolha definitiva para as próximas etapas do projeto.

## 2. Dataset

Foi utilizado o **RDD2022**, um conjunto de imagens de danos em pavimentos rodoviários que reúne registros de diferentes países. O conjunto foi obtido por meio do [Kaggle](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022), baixado e preparado localmente para utilização no projeto.

Foram consideradas quatro classes de danos:

| Classe | Descrição |
|---|---|
| D00 | Trincas longitudinais |
| D10 | Trincas transversais |
| D20 | Trincas tipo jacaré |
| D40 | Buracos ou panelas |

Para os experimentos, **5.758 imagens foram separadas para validação**, e as demais imagens disponíveis no conjunto preparado foram utilizadas no treinamento. A avaliação final foi realizada sobre as imagens de validação e considerou 8.177 instâncias anotadas.

Além da avaliação com o RDD2022, foram utilizados **20 registros externos de ruas de Londrina**, obtidos separadamente para observar como os modelos se comportavam diante de imagens diferentes das utilizadas no treinamento e na validação. Essas imagens não fazem parte do dataset e foram utilizadas apenas em uma comparação visual qualitativa, não entrando no cálculo das métricas.

## 3. Modelos avaliados

### 3.1 YOLOv8s

Foi utilizada a variante **YOLOv8s (Small)**, da família YOLOv8. O YOLO realiza a detecção em um único estágio, prevendo as classes e as posições dos objetos diretamente a partir da imagem.

Essa abordagem é conhecida por oferecer uma boa relação entre qualidade de detecção e velocidade de processamento, característica interessante para aplicações que precisam analisar muitas imagens.

### 3.2 Faster R-CNN

O Faster R-CNN utiliza duas etapas principais. Primeiro, uma rede propõe regiões da imagem que podem conter objetos; em seguida, essas regiões são classificadas e suas caixas delimitadoras são ajustadas.

Essa estrutura possui mais etapas de processamento e um treinamento com características diferentes das utilizadas pelo YOLO.

## 4. Treinamento dos modelos

Os dois modelos concluíram 40 épocas de treinamento, utilizando imagens de entrada de 640 × 640 pixels e batch 8.

| Configuração | YOLOv8s | Faster R-CNN |
|---|---|---|
| Épocas concluídas | 40 | 40 |
| Batch | 8 | 8 |
| Resolução | 640 × 640 | 640 × 640 |
| Conjunto de imagens | Completo | Variou entre as etapas |
| Checkpoint final | `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt` | `modelos/faster/2026-12-07_00-10-35/faster_model.pth` |
| Tamanho aproximado | 106,62 MB | 158,11 MB |

### 4.1 Diferenças entre as etapas do Faster R-CNN

O treinamento do Faster R-CNN foi realizado em etapas. A quantidade de imagens utilizada em cada época variou:

| Etapa | Épocas adicionadas | Limite de imagens por época |
|---|---:|---:|
| 1 | 20 | 6.000 |
| 2 | 4 | 10.000 |
| 3 | 9 | 6.000 |
| 4 | 6 | 15.000 |
| 5 | 1 | Todas as imagens disponíveis |

Assim, embora o modelo tenha concluído 40 épocas, nem todas foram executadas com a mesma quantidade de imagens. Essa diferença deve ser considerada ao comparar os processos de treinamento.

### 4.2 Interrupção e retomada

Uma diferença importante ocorreu na maneira como os treinamentos foram retomados.

No **YOLOv8s**, foi utilizado o mecanismo de retomada da Ultralytics, que permite continuar o treinamento a partir de um checkpoint preservando, quando salvo e restaurado corretamente, não apenas os pesos do modelo, mas também informações do otimizador e do agendamento da taxa de aprendizado.

No **Faster R-CNN**, o checkpoint utilizado armazenava os pesos do modelo por meio de `state_dict()`. Ao retomar o treinamento, os pesos anteriores eram carregados, mas um novo otimizador AdamW era criado. Dessa forma, o modelo preservava o aprendizado representado pelos pesos, mas não o histórico interno do otimizador.

Na prática, isso significa que a retomada do YOLO podia continuar a sequência de otimização com seu estado anterior, enquanto no Faster R-CNN o otimizador começava uma nova etapa sem o histórico acumulado anteriormente.

### 4.3 Funções de perda

Durante o treinamento, os modelos calculam perdas (*Loss*) para medir os erros das previsões e orientar os ajustes dos parâmetros.

No YOLOv8, a perda considera componentes relacionados à localização das caixas, à classificação dos objetos e à Distribution Focal Loss, que auxilia no ajuste das coordenadas.

No Faster R-CNN, as perdas estão distribuídas entre as duas etapas da arquitetura: a proposta de regiões e a classificação/refinamento das regiões. Na implementação utilizada, são considerados os componentes de classificação e regressão de caixas da RPN e das ROI Heads.

Como cada arquitetura possui seus próprios componentes e formas de cálculo, os valores absolutos de Loss não devem ser comparados diretamente entre os modelos. Eles são mais úteis para acompanhar a evolução do treinamento de cada arquitetura separadamente.

## 5. Métricas utilizadas

Para interpretar os resultados, é importante compreender o que cada métrica representa e como ela afeta uma aplicação de detecção de danos.

| Métrica | Significado | Relação com o sistema |
|---|---|---|
| **Precision** | Proporção de detecções realizadas que estão corretas. | Uma Precision maior reduz indicações incorretas de danos. |
| **Recall** | Proporção dos danos existentes que foram identificados. | Um Recall maior reduz a quantidade de danos que passam despercebidos. |
| **mAP50** | Média da precisão de detecção entre as classes, considerando IoU de 0,50. | Resume a qualidade geral das detecções com um critério de localização menos rigoroso. |
| **mAP50-95** | Média do mAP em diferentes limiares de IoU, de 0,50 a 0,95. | Avalia também o quanto as caixas previstas se ajustam às áreas dos danos. |
| **Tempo por imagem** | Tempo médio para processar uma imagem. | Ajuda a estimar a latência do sistema. |
| **FPS** | Quantidade estimada de imagens processadas por segundo. | Ajuda a avaliar a capacidade de processamento. |

Em uma aplicação de monitoramento rodoviário, tanto os falsos positivos quanto os falsos negativos são relevantes. Indicações incorretas podem gerar inspeções desnecessárias, enquanto danos não identificados podem deixar problemas reais sem acompanhamento.

O mAP considera a relação entre precisão e localização das detecções. O IoU (*Intersection over Union*) mede a sobreposição entre a caixa prevista pelo modelo e a caixa anotada como referência.

## 6. Metodologia de avaliação

A avaliação comparativa final utilizou os checkpoints dos dois modelos sobre o mesmo conjunto de validação.

| Parâmetro | Configuração |
|---|---|
| Imagens de validação | 5.758 |
| Instâncias anotadas | 8.177 |
| Resolução de entrada | 640 × 640 |
| Confiança para Precision e Recall | 0,05 |
| IoU para Precision e Recall | 0,50 |
| Confiança mínima para cálculo de AP | 0,001 |
| IoU para mAP50-95 | 0,50 a 0,95, com passo de 0,05 |

As métricas foram calculadas pela implementação de avaliação do próprio projeto. Portanto, os valores devem ser interpretados de acordo com esse procedimento e podem apresentar diferenças em relação aos resultados de outras ferramentas ou protocolos de avaliação.

A velocidade foi medida durante a execução comparativa e deve ser entendida como uma estimativa, não como um benchmark controlado com aquecimento e múltiplas repetições.

## 7. Resultados

### 7.1 Comparação geral

| Métrica | YOLOv8s | Faster R-CNN |
|---|---:|---:|
| Precision | **33,12%** | 8,62% |
| Recall | 69,67% | **74,93%** |
| mAP50 | **54,87%** | 42,22% |
| mAP50-95 | **26,04%** | 17,92% |
| Tempo médio por imagem | **31,68 ms** | 107,71 ms |
| FPS estimado | **31,56** | 9,28 |

O YOLOv8s apresentou resultados superiores em Precision, mAP50 e mAP50-95. Também teve menor tempo médio de inferência, processando aproximadamente 3,4 vezes mais imagens por segundo na medição realizada.

O Faster R-CNN apresentou Recall superior em aproximadamente 5,26 pontos percentuais. Isso indica que identificou uma parcela ligeiramente maior das instâncias anotadas, embora tenha apresentado Precision consideravelmente menor.

Portanto, os resultados mostram características diferentes: o YOLOv8s apresentou melhor equilíbrio entre as métricas gerais e velocidade, enquanto o Faster R-CNN identificou uma parcela maior dos danos existentes, mas com mais detecções incorretas.

### 7.2 Resultados por classe

Valores de mAP50 para cada classe:

| Classe | YOLOv8s | Faster R-CNN |
|---|---:|---:|
| D00 — Trinca longitudinal | **54,61%** | 45,24% |
| D10 — Trinca transversal | **54,16%** | 40,50% |
| D20 — Trinca tipo jacaré | **64,31%** | 51,33% |
| D40 — Buraco / panela | **46,41%** | 31,80% |

O YOLOv8s apresentou mAP50 superior nas quatro classes. Para ambos os modelos, D20 apresentou o melhor resultado, enquanto D40 apresentou o menor.

### 7.3 Teste com imagens externas de Londrina

Além da avaliação quantitativa com o conjunto de validação do RDD2022, foram testadas 20 imagens externas de ruas de Londrina.

O objetivo desse teste foi observar qualitativamente como os modelos se comportavam diante de imagens que não faziam parte do conjunto utilizado no treinamento e na validação. Por serem imagens externas sem anotações utilizadas nesta avaliação, elas não foram incluídas no cálculo de Precision, Recall ou mAP.

Os resultados visuais estão disponíveis nos comparativos da avaliação final. Esse teste oferece uma observação inicial sobre a generalização, mas não substitui uma avaliação quantitativa com imagens externas devidamente anotadas.

## 8. Considerações sobre os resultados

A comparação evidencia uma vantagem do YOLOv8s no conjunto de métricas gerais utilizado neste experimento. Além de apresentar valores superiores de Precision, mAP50 e mAP50-95, o modelo teve uma inferência consideravelmente mais rápida.

Essa eficiência está relacionada, entre outros fatores, à abordagem de detecção em estágio único utilizada pelo YOLO. O Faster R-CNN, por sua vez, trabalha com propostas de regiões e uma etapa posterior de classificação e refinamento, o que envolve mais processamento.

Apesar dos resultados obtidos, é importante considerar que os treinamentos não ocorreram sob condições completamente equivalentes. O Faster R-CNN passou por etapas com diferentes quantidades de imagens por época e teve o otimizador reiniciado nas retomadas. Essas condições devem ser levadas em conta ao interpretar a comparação.

Os resultados não demonstram que o Faster R-CNN tenha atingido seu limite de desempenho. Uma configuração de treinamento mais consistente e a preservação do estado do otimizador nas retomadas poderiam ser investigadas em experimentos futuros. Por outro lado, os resultados atuais já demonstram a eficiência do YOLOv8s para o cenário avaliado.

## 9. Continuidade dos experimentos

Uma possibilidade de continuidade é comparar o **YOLOv8n (Nano)** com o YOLOv8s (Small). A variante Nano possui uma estrutura menor e tende a exigir menos recursos computacionais. O experimento permitiria verificar se essa redução de tamanho mantém uma qualidade de detecção adequada para o projeto.

Para que a comparação seja útil, recomenda-se manter o mesmo dataset, divisão de treino e validação, resolução, configurações de treinamento e protocolo de avaliação. Além das métricas já utilizadas, podem ser registrados o tamanho dos checkpoints, o tempo de treinamento e inferência e o consumo de memória.

Também é possível realizar novos experimentos com o Faster R-CNN, utilizando um processo de retomada que preserve o estado do otimizador e mantendo uma quantidade fixa de imagens por época. Isso permitiria observar o comportamento do modelo sob condições mais consistentes.

## 10. Arquivos dos resultados

Os resultados da avaliação final estão disponíveis em:

`resultados/comparacoes/2026-12-09_10-08-37/`

Principais arquivos:

- `metricas.json`: métricas gerais, resultados por classe e configurações da avaliação.
- `metricas.csv`: resultados em formato tabular.
- `manifest.txt`: informações da execução e dos checkpoints utilizados.
- `comparacao_metricas.png`: comparação das métricas gerais.
- `comparacao_classes.png`: resultados por classe.
- `comparacao_velocidade.png`: comparação de velocidade.
- `comparativos_visuais/`: imagens com as detecções dos modelos, incluindo os testes visuais.

Os checkpoints utilizados foram:

- YOLOv8s: `modelos/yolo/2026-12-05_12-47-08/yolo_model.pt`
- Faster R-CNN: `modelos/faster/2026-12-07_00-10-35/faster_model.pth`

Os pesos não são versionados no repositório devido ao tamanho dos arquivos.
