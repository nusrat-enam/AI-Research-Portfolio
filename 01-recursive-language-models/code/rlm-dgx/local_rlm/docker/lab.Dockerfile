FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY pyproject.toml README.md uv.lock ./
COPY local_rlm ./local_rlm
COPY rlm ./rlm
COPY Data_analysis ./Data_analysis

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-deps -e . \
    && python -m pip install \
        datasets \
        matplotlib \
        nbclient \
        nbformat \
        numpy \
        pandas \
        pyarrow \
        pypdf \
        python-dotenv \
        requests \
        rich \
        seaborn \
        tiktoken

CMD ["bash"]
