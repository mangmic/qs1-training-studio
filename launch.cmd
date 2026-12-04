@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
set "PYTHONUTF8=1"
set "QS1_PYTHON=.venv\Scripts\python.exe"
if exist "%QS1_PYTHON%" goto dependencies

where py.exe >nul 2>&1
if errorlevel 1 goto use_path
py -3.12 -m venv .venv
if not errorlevel 1 goto dependencies

:use_path
where python.exe >nul 2>&1
if errorlevel 1 goto missing_python
python -c "import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32"
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed

:dependencies
"%QS1_PYTHON%" -c "from importlib.metadata import version; assert version('ultralytics')=='8.4.0'; version('PySide6-Essentials'); version('onnxruntime'); version('torch'); version('psutil')" >nul 2>&1
if not errorlevel 1 goto launch

echo 최초 실행: 프로젝트 전용 Python 환경에 필요한 패키지를 설치합니다.
"%QS1_PYTHON%" -c "from importlib.metadata import version; assert version('torch').split('+')[0]=='2.8.0' and version('torchvision').split('+')[0]=='0.23.0'" >nul 2>&1
if not errorlevel 1 goto install_studio
set "QS1_INDEX=https://download.pytorch.org/whl/cpu"
where nvidia-smi.exe >nul 2>&1
if errorlevel 1 goto install_torch
echo CUDA 12.8을 지원하는 NVIDIA 드라이버가 설치된 경우 Y를 선택하세요.
choice /C YN /N /M "NVIDIA CUDA 환경을 설치할까요? [Y/N] "
if errorlevel 2 goto install_torch
set "QS1_INDEX=https://download.pytorch.org/whl/cu128"

:install_torch
"%QS1_PYTHON%" -m pip --disable-pip-version-check --no-cache-dir install torch==2.8.0 torchvision==0.23.0 --index-url "%QS1_INDEX%"
if errorlevel 1 goto failed

:install_studio
"%QS1_PYTHON%" -m pip --disable-pip-version-check --no-cache-dir install -r requirements.txt
if errorlevel 1 goto failed
"%QS1_PYTHON%" -m pip check
if errorlevel 1 goto failed

:launch
"%QS1_PYTHON%" main.py
if errorlevel 1 goto failed
popd
exit /b 0

:missing_python
echo Python 3.12 64비트를 설치한 후 다시 실행해 주세요.
goto wait_error

:failed
echo 설치 또는 실행에 실패했습니다. 위 오류를 확인해 주세요.

:wait_error
pause
popd
exit /b 1
