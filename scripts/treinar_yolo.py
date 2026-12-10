"""Treinamento e avaliação das variantes YOLOv8n e YOLOv8s."""

import shutil
import torch


def treinar_yolo(data_yaml, ctx):
    """Executa o treinamento da variante selecionada com retomada e salvamento por época."""
    args = ctx.args
    device = ctx.device
    DIR_TEMP = ctx.DIR_TEMP
    criar_pasta_treinamento = ctx.criar_pasta_treinamento
    ultima_avaliacao = ctx.ultima_avaliacao
    carregar_json = ctx.carregar_json
    caminho_avaliacao = ctx.caminho_avaliacao
    definir_contexto = ctx.definir_contexto
    atualizar_manifesto_avaliacao = ctx.atualizar_manifesto_avaliacao
    atualizar_manifesto_principal = ctx.atualizar_manifesto_principal
    atualizar_progresso = ctx.atualizar_progresso
    checar_temperatura = ctx.checar_temperatura
    monitorar_batch = ctx.monitorar_batch

    from ultralytics import YOLO

    modelo_id = args.modelo_id
    variante = args.yolo_variant
    nome_modelo = f"YOLOv8{variante}"
    pasta = criar_pasta_treinamento(modelo_id, "yolo_model.pt")
    checkpoint = pasta / "yolo_model.pt"
    dados_avaliacao = carregar_json(ultima_avaliacao(modelo_id, pasta))
    dados_treinamento = dados_avaliacao.get("treinamento", {})
    epocas_concluidas = int(dados_treinamento.get("epocas_concluidas", 0))
    epocas_anteriores = int(dados_treinamento.get("epocas_anteriores", 0))

    resume = False
    continuacao = False
    epocas_treinamento = args.epochs
    epocas_meta = args.epochs

    if checkpoint.is_file():
        dados_checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
        epocas_etapa_concluidas = int(dados_checkpoint.get("epoch", -1)) + 1
        configuracoes = dados_checkpoint.get("train_args", {})
        if not isinstance(configuracoes, dict):
            configuracoes = {}
        epocas_originais = int(configuracoes.get("epochs", args.epochs))
        base_etapa = epocas_anteriores
        epocas_concluidas = max(epocas_concluidas, base_etapa + epocas_etapa_concluidas)
        meta_etapa_anterior = base_etapa + epocas_originais

        if args.epochs <= epocas_concluidas:
            print(f"O modelo já possui {epocas_concluidas} épocas concluídas.")
            print(f"A meta solicitada é {args.epochs}.")
            print("Nenhum treinamento adicional será realizado.")
            return

        if epocas_etapa_concluidas < epocas_originais and args.epochs == meta_etapa_anterior:
            modelo = YOLO(str(checkpoint))
            resume = True
            continuacao = True
            epocas_anteriores = base_etapa
            epocas_treinamento = epocas_originais
            epocas_meta = meta_etapa_anterior
            print(f"Treinamento interrompido na época {epocas_etapa_concluidas}/{epocas_originais} da etapa atual.")
            print(f"Retomando treinamento. Meta acumulada: {epocas_meta} épocas.")
        else:
            epocas_anteriores = epocas_concluidas
            epocas_treinamento = args.epochs - epocas_concluidas
            epocas_meta = args.epochs
            continuacao = True
            modelo = YOLO(str(checkpoint))
            print(f"Épocas anteriores: {epocas_concluidas}.")
            print(f"Nova meta acumulada: {epocas_meta} épocas.")
            print(f"Épocas adicionais: {epocas_treinamento}.")
    else:
        modelo = YOLO(f"yolov8{variante}.pt")
        epocas_anteriores = 0
        epocas_concluidas = 0
        print(f"Iniciando novo treinamento com {nome_modelo}.")

    arquivo_avaliacao = caminho_avaliacao(modelo_id, pasta)
    definir_contexto(modelo_id, pasta, "yolo_model.pt", epocas_concluidas,
                     epocas_anteriores, epocas_treinamento, epocas_meta,
                     continuacao, arquivo_avaliacao)

    atualizar_manifesto_avaliacao(
        modelo=modelo_id, pasta=pasta, status="Em andamento",
        epocas_concluidas=epocas_concluidas, epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento, epocas_meta=epocas_meta,
        continuacao=continuacao, status_avaliacao="Aguardando validação"
    )
    atualizar_manifesto_principal(
        modelo=modelo_id, pasta=pasta, checkpoint_nome="yolo_model.pt",
        status="Em andamento", epocas_concluidas=epocas_concluidas,
        epocas_meta=epocas_meta, continuacao=continuacao
    )

    def salvar_checkpoint(trainer):
        """Salva o checkpoint da época atual e atualiza os manifestos."""
        checar_temperatura()
        origem = Path(trainer.save_dir) / "weights" / "last.pt"
        if not origem.is_file():
            return
        shutil.copy2(origem, checkpoint)
        progresso = min(epocas_anteriores + trainer.epoch + 1, epocas_meta)
        atualizar_progresso(progresso)
        atualizar_manifesto_principal(
            modelo=modelo_id, pasta=pasta, checkpoint_nome="yolo_model.pt",
            status="Em andamento", epocas_concluidas=progresso,
            epocas_meta=epocas_meta, continuacao=continuacao
        )
        atualizar_manifesto_avaliacao(
            modelo=modelo_id, pasta=pasta, status="Em andamento",
            epocas_concluidas=progresso, epocas_anteriores=epocas_anteriores,
            epocas_etapa=epocas_treinamento, epocas_meta=epocas_meta,
            continuacao=continuacao, status_avaliacao="Aguardando validação"
        )
        print(f"Checkpoint salvo: época {progresso}/{epocas_meta}.")

    from pathlib import Path
    monitorar_batch.contador = 0
    modelo.add_callback("on_train_batch_end", monitorar_batch)
    modelo.add_callback("on_model_save", salvar_checkpoint)
    modelo.train(
        data=str(data_yaml), epochs=epocas_treinamento, batch=args.batch,
        imgsz=args.imgsz, device=str(device), workers=args.workers,
        project=str(DIR_TEMP), name=f"yolo_{variante}", exist_ok=True, resume=resume
    )

    metricas = extrair_metricas_yolo(modelo)
    epocas_concluidas = epocas_meta
    atualizar_progresso(epocas_concluidas)
    atualizar_manifesto_avaliacao(
        modelo=modelo_id, pasta=pasta, status="Concluído",
        epocas_concluidas=epocas_concluidas, epocas_anteriores=epocas_anteriores,
        epocas_etapa=epocas_treinamento, epocas_meta=epocas_meta,
        continuacao=continuacao, metricas=metricas,
        status_avaliacao="Concluída" if metricas else "Métricas indisponíveis"
    )
    atualizar_manifesto_principal(
        modelo=modelo_id, pasta=pasta, checkpoint_nome="yolo_model.pt",
        status="Concluído", epocas_concluidas=epocas_concluidas,
        epocas_meta=epocas_meta, continuacao=continuacao
    )
    print(f"Treinamento de {nome_modelo} concluído. Pesos salvos em: {checkpoint}")
    print(f"Avaliação registrada em: {arquivo_avaliacao}")


def extrair_metricas_yolo(modelo):
    """Extrai métricas finais de validação do treinador YOLO."""
    treinador = getattr(modelo, "trainer", None)
    if treinador is None:
        return {}
    resultados = getattr(treinador, "metrics", {})
    if not isinstance(resultados, dict):
        return {}

    correspondencias = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)"
    }
    return {
        nome: round(float(resultados[chave]), 5)
        for nome, chave in correspondencias.items()
        if resultados.get(chave) is not None
    }
