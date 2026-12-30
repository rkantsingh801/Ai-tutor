#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

VENV_DIR="${SCRIPT_DIR}/.venv"
APP_HOST="${EXTRACTION_HOST:-127.0.0.1}"
APP_PORT="${EXTRACTION_PORT:-5000}"
APP_URL="http://${APP_HOST}:${APP_PORT}"

if [ ! -f "${VENV_DIR}/bin/activate" ] || [ ! -x "${VENV_DIR}/bin/python" ]; then
    echo "Creating virtual environment in ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# Recreate the virtual environment if the project folder was moved or copied
if [ "${VIRTUAL_ENV:-}" != "${VENV_DIR}" ]; then
    echo "Detected relocated virtual environment; recreating in ${VENV_DIR}..."
    deactivate >/dev/null 2>&1 || true
    rm -rf "${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

if ! python -c "import pymupdf, flask, easyocr, docx, pptx, openpyxl, xlrd, bs4, faster_whisper, faiss, fastembed, llama_index.core, llama_index.embeddings.fastembed, llama_index.embeddings.ollama, llama_index.llms.ollama, llama_index.llms.google_genai, llama_index.embeddings.google_genai, google.genai, piper_tts, edge_tts, mediapipe, scipy" >/dev/null 2>&1; then
    echo "Installing dependencies from requirements.txt..."
    python -m pip install --upgrade pip
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
fi

# Configure Offline (Local Ollama/FastEmbed/Piper/FaceMesh) and Online (Cloud Gemini) runtime environment
export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export CONFIG_DIR="${CONFIG_DIR:-config}"
export VOICE_MODELS_DIR="${VOICE_MODELS_DIR:-models/voices}"
mkdir -p "${VOICE_MODELS_DIR}" "models/face" "static/characters"

if [ ! -f "models/face/face_landmarker.task" ]; then
    echo "Downloading MediaPipe FaceLandmarker model for character lip & face sync..."
    python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'models/face/face_landmarker.task')" || true
fi

if [ ! -f "${VOICE_MODELS_DIR}/en_US-ryan-medium.onnx" ] || [ ! -f "${VOICE_MODELS_DIR}/en_US-lessac-medium.onnx" ]; then
    echo "Downloading offline Men & Women Piper neural voices to ${VOICE_MODELS_DIR}..."
    python -m piper.download_voices --download-dir "${VOICE_MODELS_DIR}" en_US-ryan-medium en_US-lessac-medium || true
fi
VOICE_COUNT="$(find "${VOICE_MODELS_DIR}" -maxdepth 1 -name '*.onnx' 2>/dev/null | wc -l | tr -d ' ')"
echo "Offline Neural Voices (Men/Women): ${VOICE_COUNT} model(s) ready in ${VOICE_MODELS_DIR}."

if [ -f "${CONFIG_DIR}/api-key.txt" ]; then
    LOADED_KEY="$(python -c "
from pathlib import Path
lines = Path('${CONFIG_DIR}/api-key.txt').read_text(encoding='utf-8').splitlines()
for line in lines:
    s = line.strip()
    if not s or s.startswith('#'):
        continue
    if '=' in s:
        k, v = s.split('=', 1)
        if k.strip() in ('GEMINI_API_KEY', 'GOOGLE_API_KEY', 'API_KEY'):
            print(v.strip().strip('\"').strip(\"'\"))
            break
    else:
        print(s)
        break
" 2>/dev/null || true)"
    if [ -n "${LOADED_KEY}" ]; then
        export GEMINI_API_KEY="${GEMINI_API_KEY:-$LOADED_KEY}"
        export GOOGLE_API_KEY="${GOOGLE_API_KEY:-$LOADED_KEY}"
        echo "Cloud Gemini mode: API key loaded from ${CONFIG_DIR}/api-key.txt (Online mode ready)."
    else
        echo "Cloud Gemini mode: ${CONFIG_DIR}/api-key.txt is empty (Offline mode only)."
    fi
else
    echo "Cloud Gemini mode: ${CONFIG_DIR}/api-key.txt not found (Offline mode or env key)."
fi

if command -v ollama >/dev/null 2>&1; then
    OLLAMA_MODELS_COUNT="$(ollama list 2>/dev/null | awk 'NR>1 && NF>0 {c++} END {print c+0}')"
    DETECTED_OLLAMA_LLM="$(ollama list 2>/dev/null | awk 'NR>1 && NF>0 && tolower($1) !~ /(embed|nomic|bge|minilm|mxbai)/ { if (tolower($1) !~ /coder/) { print $1; exit } }' || true)"
    if [ -z "${DETECTED_OLLAMA_LLM}" ]; then
        DETECTED_OLLAMA_LLM="$(ollama list 2>/dev/null | awk 'NR>1 && NF>0 && tolower($1) !~ /(embed|nomic|bge|minilm|mxbai)/ {print $1; exit}')"
    fi
    if [ -z "${RAG_OFFLINE_LLM_MODEL:-}" ] && [ -n "${DETECTED_OLLAMA_LLM}" ]; then
        export RAG_OFFLINE_LLM_MODEL="${DETECTED_OLLAMA_LLM}"
    fi
    echo "System Provider (Ollama): active (${OLLAMA_MODELS_COUNT} model(s) installed at ${OLLAMA_HOST})."
else
    echo "System Provider (Ollama): ollama CLI not on PATH (using FastEmbed ONNX cache for Offline mode)."
fi

export RAG_CHUNK_SIZE="${RAG_CHUNK_SIZE:-450}"
export RAG_CHUNK_OVERLAP="${RAG_CHUNK_OVERLAP:-90}"
export RAG_MIN_CHUNK_SIZE="${RAG_MIN_CHUNK_SIZE:-60}"
export RAG_ENABLE_HYBRID_SEARCH="${RAG_ENABLE_HYBRID_SEARCH:-true}"
export RAG_ENABLE_RERANKER="${RAG_ENABLE_RERANKER:-true}"
export RAG_RERANKER_MODEL="${RAG_RERANKER_MODEL:-Xenova/ms-marco-MiniLM-L-6-v2}"
export RAG_MIN_RELEVANCE_SCORE="${RAG_MIN_RELEVANCE_SCORE:-0.08}"
export RAG_ENABLE_PARENT_CONTEXT="${RAG_ENABLE_PARENT_CONTEXT:-true}"
export RAG_ENABLE_FAITHFULNESS_GUARDRAIL="${RAG_ENABLE_FAITHFULNESS_GUARDRAIL:-true}"

export RAG_OFFLINE_EMBEDDING_MODEL="${RAG_OFFLINE_EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"
export RAG_ONLINE_EMBEDDING_MODEL="${RAG_ONLINE_EMBEDDING_MODEL:-gemini-embedding-001}"
export RAG_ONLINE_LLM_MODEL="${RAG_ONLINE_LLM_MODEL:-gemini-3.5-flash-lite}"

echo "Runtime Models [Offline]: Embedding=${RAG_OFFLINE_EMBEDDING_MODEL} | LLM=${RAG_OFFLINE_LLM_MODEL:-auto-detect}"
echo "Runtime Models [Online] : Embedding=${RAG_ONLINE_EMBEDDING_MODEL} | LLM=${RAG_ONLINE_LLM_MODEL}"
echo "Accuracy Engine         : Hybrid(FAISS+FTS5) | Reranker=${RAG_RERANKER_MODEL} | Small-to-Big | Guardrail"
echo "Character Persona       : Ramakant (Male Voice default, Face & Lip Sync active)"

if command -v xdg-open >/dev/null 2>&1; then
    (
        sleep 2
        xdg-open "${APP_URL}" >/dev/null 2>&1 || true
    ) &
fi

echo "Launching Document Extraction & Hybrid LlamaIndex RAG Studio at ${APP_URL}..."
exec python -m src.document_extraction.app
