@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
if not defined EXTRACTION_HOST set "EXTRACTION_HOST=127.0.0.1"
if not defined EXTRACTION_PORT set "EXTRACTION_PORT=5000"
set "APP_URL=http://%EXTRACTION_HOST%:%EXTRACTION_PORT%"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo Creating virtual environment in "%VENV_DIR%"...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python 3.12+ is installed and on PATH.
        pause
        exit /b 1
    )
)

call "%VENV_DIR%\Scripts\activate.bat"

python -c "import pymupdf, flask, easyocr, docx, pptx, openpyxl, xlrd, bs4, faster_whisper, faiss, fastembed, llama_index.core, llama_index.embeddings.fastembed, llama_index.embeddings.ollama, llama_index.llms.ollama, llama_index.llms.google_genai, llama_index.embeddings.google_genai, google.genai, piper_tts, edge_tts, mediapipe, scipy" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies from requirements.txt...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not defined OLLAMA_HOST set "OLLAMA_HOST=http://127.0.0.1:11434"
if not defined CONFIG_DIR set "CONFIG_DIR=config"
if not defined RAG_OFFLINE_EMBEDDING_MODEL set "RAG_OFFLINE_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5"
if not defined RAG_ONLINE_EMBEDDING_MODEL set "RAG_ONLINE_EMBEDDING_MODEL=gemini-embedding-001"
if not defined RAG_ONLINE_LLM_MODEL set "RAG_ONLINE_LLM_MODEL=gemini-3.5-flash-lite"
if not defined VOICE_MODELS_DIR set "VOICE_MODELS_DIR=models\voices"
if not exist "%VOICE_MODELS_DIR%" mkdir "%VOICE_MODELS_DIR%"
if not exist "%VOICE_MODELS_DIR%\en_US-ryan-medium.onnx" (
    echo Downloading offline Men ^& Women Piper neural voices...
    python -m piper.download_voices --download-dir "%VOICE_MODELS_DIR%" en_US-ryan-medium en_US-lessac-medium
)

if exist "%CONFIG_DIR%\api-key.txt" (
    for /f "usebackq delims=" %%K in (`python -c "from pathlib import Path; lines=Path(r'%CONFIG_DIR%/api-key.txt').read_text(encoding='utf-8').splitlines(); [print(l.split('=',1)[1].strip().strip('\"').strip(\"'\")) if '=' in l else print(l.strip()) for l in lines if l.strip() and not l.strip().startswith('#')][:1]"`) do (
        if not defined GEMINI_API_KEY set "GEMINI_API_KEY=%%K"
        if not defined GOOGLE_API_KEY set "GOOGLE_API_KEY=%%K"
    )
)

echo Opening UI at %APP_URL%...
start "" "%APP_URL%"

echo Launching Document Extraction & Hybrid LlamaIndex RAG Studio...
python -m src.document_extraction.app
endlocal
