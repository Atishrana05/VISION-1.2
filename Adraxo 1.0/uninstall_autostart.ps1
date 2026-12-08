$Startup = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $Startup "ADRAXO.lnk"
if (Test-Path $ShortcutPath) { Remove-Item $ShortcutPath -Force; Write-Host "ADRAXO auto-start disabled." -ForegroundColor Yellow }
else { Write-Host "ADRAXO auto-start shortcut was not found." }
