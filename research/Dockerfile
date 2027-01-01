FROM python:3.12-slim

# CPU only torch (don't bundle CUDA to save space)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Bake the embedding model into the image, as airflow/Dockerfile does
ENV HF_HOME=/opt/hf-cache
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')" \
    && chmod -R a+rX /opt/hf-cache
ENV HF_HUB_OFFLINE=1

WORKDIR /app
USER 185:0