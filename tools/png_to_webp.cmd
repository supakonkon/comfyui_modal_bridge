@echo off
setlocal
where py.exe >nul 2>&1
if errorlevel 1 goto python
py -3 -c "from PIL import Image,features; assert features.check('webp')" >nul 2>&1
if errorlevel 1 goto missingpy
py -3 "%~dp0png_to_webp.py" %*
goto done
:python
where python.exe >nul 2>&1
if errorlevel 1 goto missing
python -c "from PIL import Image,features; assert features.check('webp')" >nul 2>&1
if errorlevel 1 goto missingpython
python "%~dp0png_to_webp.py" %*
goto done
:missingpy
echo Install the required dependency: py -3 -m pip install -U Pillow
goto fail
:missingpython
echo Install the required dependency: python -m pip install -U Pillow
goto fail
:missing
echo Python 3 with Pillow is required.
:fail
pause
exit /b 1
:done
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
