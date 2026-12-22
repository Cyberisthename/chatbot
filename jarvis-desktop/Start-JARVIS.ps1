$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Url = "http://127.0.0.1:8742/"

function Test-JarvisUp {
  try {
    $req = [System.Net.WebRequest]::Create($Url)
    $req.Timeout = 800
    $resp = $req.GetResponse()
    $resp.Close()
    return $true
  } catch {
    return $false
  }
}

if (-not (Test-JarvisUp)) {
  $server = Join-Path $Root "Serve-JARVIS.ps1"
  Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-WindowStyle", "Hidden",
    "-File", $server
  ) | Out-Null
  $ready = $false
  for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Milliseconds 250
    if (Test-JarvisUp) { $ready = $true; break }
  }
  if (-not $ready) {
    Write-Host "JARVIS could not start its local server."
    exit 1
  }
}

$edge = @(
  "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
  "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if ($edge) {
  Start-Process -FilePath $edge -ArgumentList @("--app=$Url")
} else {
  Start-Process $Url
}
