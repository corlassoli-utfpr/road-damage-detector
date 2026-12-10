FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# Instala as dependências do projeto sem substituir o PyTorch e o Torchvision
# já compatíveis com CUDA presentes na imagem base.
COPY requirements.txt .
RUN grep -vE '^(torch|torchvision)([<=>].*)?$' requirements.txt > /tmp/requirements-docker.txt \
    && python -m pip install --no-cache-dir -r /tmp/requirements-docker.txt

COPY . .

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python"]
