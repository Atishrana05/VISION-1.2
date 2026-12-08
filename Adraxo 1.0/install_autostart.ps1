# ADRAXO Windows login auto-start installer
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPythonw = Join-Path $ProjectDir ".venv\Scripts\pythonw.exe"
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (Test-Path $VenvPythonw) {
    $Pythonw = $VenvPythonw
} else {
    $Python = (Get-Command python.exe -ErrorAction Stop).Source
    $Pythonw = Join-Path (Split-Path $Python) "pythonw.exe"
    if (-not (Test-Path $Pythonw)) { throw "pythonw.exe not found. Create the .venv first, then rerun this installer." }
}
$Startup = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $Startup "ADRAXO.lnk"
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Pythonw
$Shortcut.Arguments = '"' + (Join-Path $ProjectDir "Adraxo.py") + '"'
$Shortcut.WorkingDirectory = $ProjectDir
$Shortcut.Description = "Start ADRAXO when you sign in to Windows"
$Shortcut.Save()
Write-Host "ADRAXO auto-start enabled. It will launch after your next Windows sign-in." -ForegroundColor Green
Write-Host "To disable: run .\uninstall_autostart.ps1"
