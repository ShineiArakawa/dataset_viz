ARG BASE_IMAGE
FROM ${BASE_IMAGE}

USER root

ENV PATH /root/.local/bin:$PATH

RUN apt update && DEBIAN_FRONTEND=noninteractive apt install --no-install-recommends -y \ 
    locales  \
    libssl-dev \
    libffi-dev \
    zlib1g-dev \
    liblzma-dev \
    libbz2-dev \
    libreadline-dev \
    libsqlite3-dev \
    tk-dev \
    python3-dev \
    python3-pip \
    ca-certificates \ 
    curl \
    ffmpeg \
    libsm6 \
    libxext6

RUN localedef -f UTF-8 -i ja_JP ja_JP.UTF-8

ENV LANG ja_JP.UTF-8
ENV LANGUAGE ja_JP:ja
ENV LC_ALL ja_JP.UTF-8
ENV TZ JST-9

# uvをインストール
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# ファイルのコピー
RUN mkdir /app
COPY ./pyproject.toml /app/pyproject.toml
COPY ./server.py /app/server.py
COPY ./lib /app/lib

# ライブラリのインストール
WORKDIR /app

RUN uv sync

# サーバの起動
ENTRYPOINT [ "uv", "run", "uvicorn", "--host", "0.0.0.0", "--port", "54482", "--worker", "16", "server:app" ]
