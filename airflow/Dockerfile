FROM apache/airflow:2.9.0

COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

# dbt venv
USER root
RUN python -m venv /opt/dbt-venv \ 
    && /opt/dbt-venv/bin/pip install --no-cache-dir dbt-core==1.12.5 dbt-duckdb==1.11.0
RUN python -m venv /opt/ml-venv \
    && /opt/ml-venv/bin/pip install --no-cache-dir \
        mlflow-skinny==3.17.2 xgboost-cpu==3.4.1 scikit-learn==1.9.1 pandas==3.1.0 duckdb==2.0.0 \
        deltalake==0.25.5 pyarrow==25.0.1

# RAG venv for filings_ingest 
ENV HF_HOME=/opt/hf-cache
RUN python -m venv /opt/rag-venv \
    # CPU only torch (don't bundle CUDA to save space)
    && /opt/rag-venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \ 
    && /opt/rag-venv/bin/pip install --no-cache-dir \
        sentence-transformers==6.3.0 "psycopg[binary]==3.3.10" pgvector==0.5.1 edgartools==6.7.0 \
    && /opt/rag-venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')" \
    && chmod -R a+rX /opt/hf-cache
# model is already baked into the Docker image
ENV HF_HUB_OFFLINE=1

USER airflow

RUN /opt/dbt-venv/bin/python -c "import duckdb; duckdb.sql('INSTALL delta')" \
    && chmod -R g+rwX /home/airflow/.duckdb