# GPU VM-এ Ilma fine-tune-এর পরিবেশ: CUDA PyTorch, training-এর library, llama.cpp (GGUF), docker CLI।
# repo-র মূল ফোল্ডার থেকে বানান আর চালান (finetune/README.md-এর "GPU মেশিনে পুরো রান" দেখুন):
#
#   docker build -f training/finetune/Dockerfile --build-arg LLAMA_CPP_REF=<release tag> -t ilma-train .
#
# কোনো token এখানে নেই; HF_TOKEN চালানোর সময় `-e HF_TOKEN` দিয়ে environment থেকে আসে।
# Ollama এখানে নেই: export GGUF আর Modelfile বানায়, `ollama create` VPS-এ হয়।

# verify on hub.docker.com: tag
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

# docker.io: শুধু CLI লাগে; sandbox container চলে host-এর Docker-এ (socket mount করে)
RUN apt-get update \
 && apt-get install -y --no-install-recommends git cmake build-essential docker.io ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY training/finetune/requirements.txt training/finetune/requirements-train.txt /tmp/req/
RUN pip install -r /tmp/req/requirements-train.txt

# llama.cpp: GGUF বানানো (convert_hf_to_gguf.py) আর llama-quantize। release tag দিতেই হবে
# (github.com/ggml-org/llama.cpp/releases থেকে, যেমন --build-arg LLAMA_CPP_REF=b5000), যাতে
# প্রতিবার একই কোড আসে।
ARG LLAMA_CPP_REF
RUN test -n "$LLAMA_CPP_REF" || { echo "pass --build-arg LLAMA_CPP_REF=<llama.cpp release tag>" >&2; exit 1; } \
 && git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
 && cd /opt/llama.cpp && git checkout "$LLAMA_CPP_REF" \
 && cmake -B build -DLLAMA_CURL=OFF && cmake --build build --target llama-quantize -j \
 && pip install /opt/llama.cpp/gguf-py sentencepiece protobuf
# llama.cpp-র নিজের requirements ফাইল CPU-র torch বসায়, তাই শুধু gguf-py আর যা লাগে সেটুকু।
# build-এর সময়েই যাচাই: convert script-এর সব import আছে আর quantize binary আছে, যাতে
# ঘণ্টার পর ঘণ্টা GPU রানের শেষে export-এ গিয়ে না ভাঙে।
RUN python /opt/llama.cpp/convert_hf_to_gguf.py --help >/dev/null \
 && test -x /opt/llama.cpp/build/bin/llama-quantize
ENV LLAMA_CPP_DIR=/opt/llama.cpp
