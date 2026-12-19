#!/usr/bin/env bash
# Start the server: OpenAI-compatible API and web UI on http://127.0.0.1:8080
# env: CTX=262144 (up to 524288 on 24 GB)  PORT=8080  MODELS=<folder>  TREE=16 (0 = plain chain drafts)
# Further llama-server flags can be added on the command line, e.g. ./run.sh --lora my-adapter.gguf
set -euo pipefail
ROOT=$(dirname "$(readlink -f "$0")"); . "$ROOT/versions.env"; MODELS=${MODELS:-$ROOT/models}
BIN=${LLAMA_BIN:-$ROOT/llama.cpp/build/bin/llama-server}
[[ -x $BIN && -f $MODELS/$TARGET && -f $MODELS/$DRAFT ]] || { echo "not installed yet, run ./install.sh first" >&2; exit 1; }
export SPEC_TREE_N=${TREE:-16}
exec "$BIN" -m "$MODELS/$TARGET" -ngl 999 -fa on -np 1 -c "${CTX:-262144}" -ctk q8_0 -ctv q8_0 \
  --model-draft "$MODELS/$DRAFT" -ngld 999 --spec-type draft-dflash --spec-draft-n-max "${DMAX:-15}" \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port "${PORT:-8080}" --alias muse-glimmer-1.5-30b "$@"
