FROM ubuntu:24.04

USER root

ENV PATH /root/.local/bin:$PATH

RUN apt update && DEBIAN_FRONTEND=noninteractive apt install --no-install-recommends -y \ 
    git \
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

# ライブラリのインストール (サーバに必要なものだけ。ビューア用の GUI ライブラリは入れない)
WORKDIR /app

RUN uv sync --no-default-groups

# サーバの起動
# 1プロセスで複数のビューアを同時に捌ける (読み込みはスレッドプールで並列に動く)。
# プロセスを増やすとプロセスごとにデータセットの索引を持つので、必要なときだけ DATASET_VIZ_WORKERS で増やす。
ENTRYPOINT [ "uv", "run", "--no-sync", "python", "server.py", "--host", "0.0.0.0", "--port", "54482" ]

