@echo off
setlocal
pushd "%~dp0"

set "PYTHON=%CD%\.venv\Scripts\python.exe"
set "MODEL_DIR=pretrained_models\Fun-CosyVoice3-0.5B"
set "PORT=50000"
set "SERVER=fastapi"

if not "%~1"=="" set "SERVER=%~1"
if not "%~2"=="" set "MODEL_DIR=%~2"
if not "%~3"=="" set "PORT=%~3"

if not exist "%PYTHON%" (
    echo Virtual environment not found: %PYTHON%
    echo Create it with: py -3.10 -m venv .venv
    popd
    exit /b 1
)

if not exist "%MODEL_DIR%" (
    echo Model directory not found: %MODEL_DIR%
    echo Run .venv\Scripts\python.exe download_models.py first.
    popd
    exit /b 1
)

echo Starting %SERVER% on port %PORT% with %MODEL_DIR%
if /i "%SERVER%"=="webui" (
    "%PYTHON%" webui.py --port "%PORT%" --model_dir "%MODEL_DIR%"
) else if /i "%SERVER%"=="fastapi" (
    "%PYTHON%" runtime\python\fastapi\server.py --port "%PORT%" --model_dir "%MODEL_DIR%"
) else (
    echo Unknown server "%SERVER%". Use fastapi or webui.
    popd
    exit /b 2
)

if errorlevel 1 (
    popd
    exit /b 1
)
popd
