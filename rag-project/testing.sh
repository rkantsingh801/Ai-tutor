#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

VENV_DIR="${SCRIPT_DIR}/.venv"
TESTING_HOST="${TESTING_HOST:-127.0.0.1}"
TESTING_PORT="${TESTING_PORT:-5050}"
APP_URL="http://${TESTING_HOST}:${TESTING_PORT}"

if [ ! -f "${VENV_DIR}/bin/activate" ] || [ ! -x "${VENV_DIR}/bin/python" ]; then
    echo "Creating virtual environment in ${VENV_DIR}..."
    rm -rf "${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

if [ "${VIRTUAL_ENV:-}" != "${VENV_DIR}" ]; then
    echo "Detected relocated virtual environment; recreating in ${VENV_DIR}..."
    deactivate >/dev/null 2>&1 || true
    rm -rf "${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

if ! python -c "import flask, pymupdf, easyocr, docx, pptx, openpyxl, xlrd, bs4, faster_whisper" >/dev/null 2>&1; then
    echo "Installing dependencies from testing/requirements.txt..."
    python -m pip install --upgrade pip
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r testing/requirements.txt
fi

if command -v xdg-open >/dev/null 2>&1; then
    (
        sleep 2
        xdg-open "${APP_URL}" >/dev/null 2>&1 || true
    ) &
fi

echo "Launching Extraction Performance Tester at ${APP_URL}..."
exec python testing/testing.py
