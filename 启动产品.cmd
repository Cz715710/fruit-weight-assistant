@echo off
setlocal
cd /d "%~dp0"
set "FRUIT_RTDETR_DIR=%CD%\models\rtdetr"
set "FRUIT_SAM2_DIR=%CD%\models\sam2"
set "FRUIT_VISION_DEVICE=cpu"
set "PYTHONUTF8=1"
if exist "%CD%\models\ppocrv5\PP-OCRv5_mobile_det_infer\inference.pdiparams" (
    if not defined FRUIT_OCR_DET_DIR set "FRUIT_OCR_DET_DIR=%CD%\models\ppocrv5\PP-OCRv5_mobile_det_infer"
    if not defined FRUIT_OCR_REC_DIR set "FRUIT_OCR_REC_DIR=%CD%\models\ppocrv5\PP-OCRv5_mobile_rec_infer"
    if not defined FRUIT_OCR_BACKEND set "FRUIT_OCR_BACKEND=paddle_inference"
)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" run_demo.py %*
    goto done
)
py -3.11 run_demo.py %*
:done
if errorlevel 1 pause
