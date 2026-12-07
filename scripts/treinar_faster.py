"""Treinamento do Faster R-CNN."""

import torch

from dataset_rdd import RDDDataset, collate_fn


def treinar_faster(ctx):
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
    checkpoint = pasta / "faster_model.pth"
    dados_avaliacao = carregar_json(ultima_avaliacao("faster", pasta))
    dados_treinamento = dados_avaliacao.get("treinamento", {})
    epocas_concluidas = int(dados_treinamento.get("epocas_concluidas", 0))

    if args.epochs <= epocas_concluidas:
        print(f"O modelo já possui {epocas_concluidas} épocas concluídas.")
        print(f"A meta solicitada é {args.epochs}.")
        print("Nenhum treinamento adicional será realizado.")
        return

    epocas_anteriores = epocas_concluidas
    epocas_treinamento = args.epochs - epocas_concluidas
    continuacao = checkpoint.is_file()
    print(f"Épocas anteriores: {epocas_anteriores}.")
    print(f"Épocas adicionais: {epocas_treinamento}.")
    print(f"Nova meta acumulada: {args.epochs}.")

    if continuacao:
        print("Carregando pesos anteriores do Faster R-CNN.")
        modelo = fasterrcnn_resnet50_fpn(weights=None, min_size=args.imgsz, max_size=args.imgsz)
    else:
        print("Iniciando novo Faster R-CNN.")
        modelo = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=args.imgsz, max_size=args.imgsz
        )

    modelo.roi_heads.box_predictor = FastRCNNPredictor(
        modelo.roi_heads.box_predictor.cls_score.in_features, 5
    )
    if continuacao:
        modelo.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False))
    modelo.to(device)

    arquivo_avaliacao = caminho_avaliacao("faster", pasta)
    definir_contexto(
        "faster", pasta, "faster_model.pth", epocas_concluidas,
        epocas_anteriores, epocas_treinamento, args.epochs,
        continuacao, arquivo_avaliacao
    )

    otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    dataset = RDDDataset(args.limit, DIR_DATASET)
    total_imagens = sum(
        1 for p in (DIR_DATASET / "train" / "images").iterdir()
        if p.suffix.lower() in RDDDataset.EXTENSOES
    )
    print(f"Imagens selecionadas para treinamento: {len(dataset)} de {total_imagens}.", flush=True)

    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )
    print(
        f"Batches por época: {len(loader)} | Batch size: {args.batch} | Workers: {args.workers}",
        flush=True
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

    for epoca in range(1, epocas_treinamento + 1):
        modelo.train()
        perda_total = 0.0
        barra = tqdm(
            loader, desc=f"Época {epocas_concluidas + epoca}/{args.epochs}",
            unit="batch", dynamic_ncols=True
        )

        for passo, (imagens, alvos) in enumerate(barra, start=1):
            if passo % 50 == 0:
                checar_temperatura()

            imagens = [imagem.to(device) for imagem in imagens]
            alvos = [{k: v.to(device) for k, v in alvo.items()} for alvo in alvos]
            otimizador.zero_grad()

            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                perdas = sum(modelo(imagens, alvos).values())

            if not torch.isfinite(perdas):
                raise RuntimeError(
                    f"Loss inválida ({perdas.item()}) no batch {passo}. "
                    "Treinamento interrompido para evitar salvar pesos corrompidos."
                )

            scaler.scale(perdas).backward()
            scaler.step(otimizador)
            scaler.update()

            valor_perda = perdas.item()
            perda_total += valor_perda
            barra.set_postfix(
                loss=f"{valor_perda:.4f}",
                media=f"{perda_total / passo:.4f}"
            )

        torch.save(modelo.state_dict(), checkpoint)
        media = perda_total / len(loader)
        epocas_concluidas = epocas_anteriores + epoca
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
            flush=True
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
    print(f"Treinamento concluído. Pesos salvos em: {checkpoint}")
    print(f"Manifesto individual: {arquivo_avaliacao}")
