"""Treinamento do Faster R-CNN."""

import os

import torch

from dataset_rdd import RDDDataset, collate_fn


def salvar_checkpoint(caminho, modelo, otimizador, epoca):
    """Salva o estado completo do treinamento de forma segura."""
    checkpoint = {
        "epoch": epoca,
        "model_state_dict": modelo.state_dict(),
        "optimizer_state_dict": otimizador.state_dict(),
        # Estados aleatórios ajudam a manter a continuidade entre execuções.
        "torch_rng_state": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    # Primeiro grava em um arquivo temporário para evitar perder o checkpoint
    # anterior caso a gravação seja interrompida.
    caminho_temp = caminho.with_name(caminho.name + ".tmp")
    torch.save(checkpoint, caminho_temp)
    os.replace(caminho_temp, caminho)


def treinar_faster(ctx):
    """Executa o treinamento do Faster R-CNN com retomada e checkpoints por época."""
    args = ctx.args
    device = ctx.device
    DIR_DATASET = ctx.DIR_DATASET
    criar_pasta_treinamento = ctx.criar_pasta_treinamento
    ultima_avaliacao = ctx.ultima_avaliacao
    carregar_json = ctx.carregar_json
    caminho_avaliacao = ctx.caminho_avaliacao
    definir_contexto = ctx.definir_contexto
    atualizar_manifesto_avaliacao = ctx.atualizar_manifesto_avaliacao
    atualizar_manifesto_principal = ctx.atualizar_manifesto_principal
    atualizar_progresso = ctx.atualizar_progresso
    checar_temperatura = ctx.checar_temperatura

    from tqdm import tqdm
    from torch.utils.data import DataLoader
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    pasta = criar_pasta_treinamento("faster", "faster_model.pth")
    checkpoint_path = pasta / "faster_model.pth"

    # O manifesto é usado para descobrir as épocas de checkpoints antigos.
    dados_avaliacao = carregar_json(ultima_avaliacao("faster", pasta))
    dados_treinamento = dados_avaliacao.get("treinamento", {})
    epocas_concluidas = int(dados_treinamento.get("epocas_concluidas", 0))

    # Carrega o checkpoint uma única vez e identifica o formato salvo.
    dados_checkpoint = None
    checkpoint_completo = False
    continuacao = checkpoint_path.is_file()

    if continuacao:
        print("Carregando checkpoint anterior do Faster R-CNN.")
        dados_checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        checkpoint_completo = (
            isinstance(dados_checkpoint, dict)
            and "model_state_dict" in dados_checkpoint
        )

        if checkpoint_completo:
            # O número de épocas do checkpoint é a referência mais confiável.
            epocas_concluidas = int(dados_checkpoint.get("epoch", epocas_concluidas))

    if args.epochs <= epocas_concluidas:
        print(f"O modelo já possui {epocas_concluidas} épocas concluídas.")
        print(f"A meta solicitada é {args.epochs}.")
        print("Nenhum treinamento adicional será realizado.")
        return

    epocas_anteriores = epocas_concluidas
    epocas_treinamento = args.epochs - epocas_concluidas
    print(f"Épocas anteriores: {epocas_anteriores}.")
    print(f"Épocas adicionais: {epocas_treinamento}.")
    print(f"Nova meta acumulada: {args.epochs}.")

    if continuacao:
        # Checkpoints antigos contêm apenas os pesos; os novos também guardam
        # o estado do otimizador e informações para retomar o treinamento.
        modelo = fasterrcnn_resnet50_fpn(
            weights=None, min_size=args.imgsz, max_size=args.imgsz
        )
    else:
        print("Iniciando novo Faster R-CNN.")
        modelo = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=args.imgsz,
            max_size=args.imgsz,
        )

    modelo.roi_heads.box_predictor = FastRCNNPredictor(
        modelo.roi_heads.box_predictor.cls_score.in_features, 5
    )

    if continuacao:
        pesos = (
            dados_checkpoint["model_state_dict"]
            if checkpoint_completo
            else dados_checkpoint
        )
        modelo.load_state_dict(pesos)

    modelo.to(device)

    # O otimizador precisa existir antes de restaurarmos seu estado salvo.
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
    if checkpoint_completo:
        estado_otimizador = dados_checkpoint.get("optimizer_state_dict")
        if estado_otimizador is not None:
            otimizador.load_state_dict(estado_otimizador)
            print("Estado do AdamW restaurado.")
        else:
            print("Checkpoint sem estado do otimizador; iniciando AdamW novamente.")
    elif continuacao:
        print("Checkpoint antigo: os pesos foram recuperados, mas o AdamW será reiniciado.")

    arquivo_avaliacao = caminho_avaliacao("faster", pasta)
    definir_contexto(
        "faster", pasta, "faster_model.pth", epocas_concluidas,
        epocas_anteriores, epocas_treinamento, args.epochs,
        continuacao, arquivo_avaliacao
    )

    dataset = RDDDataset(args.limit, DIR_DATASET)
    total_imagens = sum(
        1 for p in (DIR_DATASET / "train" / "images").iterdir()
        if p.suffix.lower() in RDDDataset.EXTENSOES
    )
    print(
        f"Imagens selecionadas para treinamento: {len(dataset)} de {total_imagens}.",
        flush=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    print(
        f"Batches por época: {len(loader)} | Batch size: {args.batch} | Workers: {args.workers}",
        flush=True,
    )

    atualizar_manifesto_avaliacao(
        modelo="faster", pasta=pasta, status="Em andamento",
        epocas_concluidas=epocas_concluidas, epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento, epocas_meta=args.epochs,
        continuacao=continuacao, status_avaliacao="Não realizada"
    )
    atualizar_manifesto_principal(
        modelo="faster", pasta=pasta, checkpoint_nome="faster_model.pth",
        status="Em andamento", epocas_concluidas=epocas_concluidas,
        epocas_meta=args.epochs, continuacao=continuacao
    )

    # Restaura os geradores aleatórios depois de preparar o modelo e os dados.
    # Assim, a próxima época continua com o estado salvo no fim da anterior.
    if checkpoint_completo and "torch_rng_state" in dados_checkpoint:
        torch.set_rng_state(dados_checkpoint["torch_rng_state"].cpu())

    if (
        checkpoint_completo
        and device.type == "cuda"
        and "cuda_rng_state" in dados_checkpoint
    ):
        estados_cuda = dados_checkpoint["cuda_rng_state"]
        if len(estados_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([estado.cpu() for estado in estados_cuda])
        else:
            print("Quantidade de GPUs diferente; estado aleatório CUDA não restaurado.")

    for epoca in range(1, epocas_treinamento + 1):
        modelo.train()
        perda_total = 0.0
        barra = tqdm(
            loader,
            desc=f"Época {epocas_anteriores + epoca}/{args.epochs}",
            unit="batch",
            dynamic_ncols=True,
        )

        for passo, (imagens, alvos) in enumerate(barra, start=1):
            if passo % 50 == 0:
                checar_temperatura()

            imagens = [imagem.to(device) for imagem in imagens]
            alvos = [
                {chave: valor.to(device) for chave, valor in alvo.items()}
                for alvo in alvos
            ]
            otimizador.zero_grad()

            # Usa precisão total para reduzir o risco de instabilidade numérica.
            perdas = sum(modelo(imagens, alvos).values())

            if not torch.isfinite(perdas):
                raise RuntimeError(
                    f"Loss inválida ({perdas.item()}) no batch {passo}. "
                    "Treinamento interrompido para evitar salvar pesos corrompidos."
                )

            perdas.backward()
            otimizador.step()

            valor_perda = perdas.item()
            perda_total += valor_perda
            barra.set_postfix(
                loss=f"{valor_perda:.4f}",
                media=f"{perda_total / passo:.4f}",
            )

        # Salva o estado completo somente após concluir a época.
        epocas_concluidas = epocas_anteriores + epoca
        salvar_checkpoint(checkpoint_path, modelo, otimizador, epocas_concluidas)

        media = perda_total / len(loader)
        atualizar_progresso(epocas_concluidas)

        atualizar_manifesto_avaliacao(
            modelo="faster", pasta=pasta, status="Em andamento",
            epocas_concluidas=epocas_concluidas, epocas_anteriores=epocas_anteriores,
            epocas_etapa=epocas_treinamento, epocas_meta=args.epochs,
            continuacao=continuacao, status_avaliacao="Não realizada"
        )
        atualizar_manifesto_principal(
            modelo="faster", pasta=pasta, checkpoint_nome="faster_model.pth",
            status="Em andamento", epocas_concluidas=epocas_concluidas,
            epocas_meta=args.epochs, continuacao=continuacao
        )
        print(
            f"Época {epocas_concluidas}/{args.epochs} - Loss: {media:.4f} - Checkpoint salvo.",
            flush=True,
        )

    atualizar_manifesto_avaliacao(
        modelo="faster", pasta=pasta, status="Concluído",
        epocas_concluidas=args.epochs, epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento, epocas_meta=args.epochs,
        continuacao=continuacao, status_avaliacao="Pendente"
    )
    atualizar_manifesto_principal(
        modelo="faster", pasta=pasta, checkpoint_nome="faster_model.pth",
        status="Concluído", epocas_concluidas=args.epochs,
        epocas_meta=args.epochs, continuacao=continuacao
    )
    print(f"Treinamento concluído. Checkpoint salvo em: {checkpoint_path}")
    print(f"Manifesto individual: {arquivo_avaliacao}")
