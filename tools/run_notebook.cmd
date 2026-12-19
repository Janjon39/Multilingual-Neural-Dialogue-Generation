@echo off
REM Execute a notebook in place (no cell timeout). Usage: tools\run_notebook.cmd 03_model1_gru_seq2seq
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HOME=%~dp0..\.hf_cache
cd /d "%~dp0..\notebooks"
"..\.venv\Scripts\jupyter.exe" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 %1.ipynb > "..\outputs\run_%1.log" 2>&1
echo exit %ERRORLEVEL% >> "..\outputs\run_%1.log"
