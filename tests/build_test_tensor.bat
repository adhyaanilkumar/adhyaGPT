@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
  echo vcvars64.bat failed
  exit /b 1
)
pushd "%~dp0\.."
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" -std=c++17 -O2 -arch=sm_89 -Iinclude src\tensor.cu tests\test_tensor.cu -o tests\test_tensor.exe
set ERR=%ERRORLEVEL%
popd
exit /b %ERR%
