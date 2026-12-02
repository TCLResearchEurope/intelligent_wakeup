<#
.SYNOPSIS
  Intelligent Wakeup Simulator container on Windows (Docker Desktop): load the image (once), run it, show the boot checks.

.EXAMPLE
  .\run-iwsim.ps1 -Image .\intelligent-wakeup-sim-20261201-1ea508a.tar.gz     # first time: verify + docker load, then run
  .\run-iwsim.ps1                                                 # later: run intelligent-wakeup-sim:latest
  .\run-iwsim.ps1 -Check full                                     # boot checks only, full (sha256 + self-tests)
#>
param(
  [string]$Image = "",                                       # .tar.gz from docker/build.sh --save (optional)
  [string]$Tag = "intelligent-wakeup-sim:latest",
  [int]$Port = 8765,
  [string]$SwapUrl = "http://host.docker.internal:8080",     # llama-swap from start-models.ps1
  [ValidateSet("llama-swap", "fixed")] [string]$Backend = "llama-swap",
  [string]$Check = ""                                         # "quick" | "full": run the checks and exit
)
$ErrorActionPreference = "Stop"
if ($Image) {
  $sumFile = "$Image.sha256"
  if (Test-Path $sumFile) {
    $want = ((Get-Content $sumFile) -split '\s+')[0].ToLower()
    Write-Host "sha256 of $Image ..." -ForegroundColor Cyan
    $got = (Get-FileHash -Algorithm SHA256 $Image).Hash.ToLower()
    if ($got -ne $want) { throw "checksum mismatch: $got, expected $want -- the copy is damaged" }
    Write-Host "checksum ok" -ForegroundColor Green
  } else { Write-Warning "no $sumFile next to the image: copy integrity not verified" }
  docker load -i $Image
  if ($LASTEXITCODE -ne 0) { throw "docker load failed" }
}
$envs = @("-e", "IWSIM_SWITCH_BACKEND=$Backend", "-e", "IWSIM_SWAP_URL=$SwapUrl", "-e", "IWSIM_LLM_URL=$SwapUrl/v1")
if ($Check) {
  docker run --rm -v iwsim-data:/app/data @envs $Tag check $Check
  exit $LASTEXITCODE
}
docker rm -f intelligent-wakeup-sim 2>$null | Out-Null
docker run -d --name intelligent-wakeup-sim -p "127.0.0.1:${Port}:8765" -v iwsim-data:/app/data --restart unless-stopped @envs $Tag
if ($LASTEXITCODE -ne 0) { throw "docker run failed" }
Write-Host "boot checks (the first start runs the full set: sha256 of every file + speech model self-tests, ~1 min) ..." -ForegroundColor Cyan
$deadline = (Get-Date).AddMinutes(6)
while ((Get-Date) -lt $deadline) {
  Start-Sleep 3
  $state = docker inspect -f "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}" intelligent-wakeup-sim
  if ($state -like "exited*") { docker logs intelligent-wakeup-sim; throw "container stopped: boot checks failed (see above)" }
  if ($state -like "*healthy" -and $state -notlike "*unhealthy") { break }
}
docker logs intelligent-wakeup-sim 2>&1 | Select-String -Pattern "^\s*(ok|WARN|FAIL)\s|^\[|^result" | ForEach-Object { $_.Line }
Write-Host "`nIntelligent Wakeup Simulator: http://localhost:$Port   ·   Replay: http://localhost:$Port/replay/   ·   checks: http://localhost:$Port/api/checks?html" -ForegroundColor Green
Start-Process "http://localhost:$Port"
