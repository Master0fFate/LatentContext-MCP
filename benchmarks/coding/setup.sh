#!/usr/bin/env bash
# Linux x86-64. Pinned upstreams, model weights and inference engine.
set -euo pipefail
mkdir -p "$LC_LAB/bin"
cd "$LC_LAB"
clone() {
  git init -q "$1"
  git -C "$1" fetch -q --depth=1 "https://github.com/$2.git" "$3"
  git -C "$1" checkout -q --detach FETCH_HEAD
}
fetch() {
  curl -fsSL --retry 3 "$1" -o "$2"
  echo "$3  $2" | sha256sum -c -
}
clone date-fns date-fns/date-fns a9739fb3e5384a810e90d7376446f6d84ecc5029
clone es-toolkit toss/es-toolkit bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a
clone ast ast-grep/ast-grep-mcp db0ab0969b4f7e69f6a6fc4362313008a5811db1
clone code-index-mcp johnhuang316/code-index-mcp 543f028442d98109f8835c42e22b13f870b71be7
(cd ast && uv sync --frozen --no-dev --python 3.13)
uv venv --python 3.12 env
uv pip install --python env/bin/python ./code-index-mcp 'mcp==1.30.0'
fetch https://github.com/ast-grep/ast-grep/releases/download/0.51.4/app-x86_64-unknown-linux-gnu.zip ast.zip d45e3e09868fe7feda84a8d3ea507529c651b5a251e4a39b628a4030180b02e1
unzip -oq ast.zip -d bin
fetch https://github.com/ggml-org/llama.cpp/releases/download/b13714/llama-b13714-bin-ubuntu-x64.tar.gz llama.tgz bae7c0b5fb88203158e48c78875c14a8e80181492e216987e08e392c50e48add
tar -xzf llama.tgz
case "$1" in
  qwen) model=unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
        digest=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597;;
  lfm) model=LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
       digest=b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5;;
  coder) model=Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/f74adce6aa16316c625447af059dbebe4983757c/qwen2.5-coder-3b-instruct-q4_k_m.gguf
         digest=724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7;;
  *) exit 2;;
esac
fetch "https://huggingface.co/$model?download=true" "$1.gguf" "$digest"
