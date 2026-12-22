$ErrorActionPreference = "Stop"
$Source = Split-Path -Parent $MyInvocation.MyCommand.Path
$Target = Join-Path $env:LOCALAPPDATA "JARVIS"

Write-Host "Installing JARVIS to $Target"

New-Item -ItemType Directory -Force -Path $Target | Out-Null

$skip = @("JARVIS-for-Windows.zip")
Get-ChildItem -LiteralPath $Source -Force | Where-Object { $skip -notcontains $_.Name } | ForEach-Object {
  $dest = Join-Path $Target $_.Name
  if ($_.PSIsContainer) {
    Copy-Item -LiteralPath $_.FullName -Destination $dest -Recurse -Force
  } else {
    Copy-Item -LiteralPath $_.FullName -Destination $dest -Force
  }
}

$startScript = Join-Path $Target "Start-JARVIS.ps1"
$shell = New-Object -ComObject WScript.Shell

function New-JarvisShortcut([string]$Path) {
  $shortcut = $shell.CreateShortcut($Path)
  $shortcut.TargetPath = "powershell.exe"
  $shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$startScript`""
  $shortcut.WorkingDirectory = $Target
  $shortcut.WindowStyle = 7
  $shortcut.Description = "J.A.R.V.I.S. local assistant"
  $shortcut.Save()
}

$desktop = [Environment]::GetFolderPath("Desktop")
$startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
New-JarvisShortcut (Join-Path $desktop "JARVIS.lnk")
New-JarvisShortcut (Join-Path $startMenu "JARVIS.lnk")

Write-Host "Desktop and Start Menu shortcuts created."
& $startScript
