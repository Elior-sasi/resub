# Start the packaged app in server mode and drive a whole run through its HTTP API on a generated clip.
$ErrorActionPreference = "Stop"
$env:FFMPEG = "$PWD\bin\ffmpeg.exe"
python tests/make_clip.py "$PWD\פרק_בדיקה.mp4"
$p = Start-Process -FilePath "dist\Resub\Resub.exe" -ArgumentList "--server" -PassThru
Start-Sleep 12
$B = "http://127.0.0.1:8790"
$v = ("$PWD\פרק_בדיקה.mp4" -replace '\\','/')
Invoke-RestMethod -Method Post "$B/api/open" -Body (@{path=$v} | ConvertTo-Json) -ContentType "application/json"
Invoke-RestMethod -Method Post "$B/api/settings" -Body '{"settings":{"surya":false}}' -ContentType "application/json"
Invoke-RestMethod -Method Post "$B/api/run" -Body '{"job":"run"}' -ContentType "application/json"
for ($i=0; $i -lt 120; $i++) { Start-Sleep 5; $s = Invoke-RestMethod "$B/api/status"; if (-not $s.running) { break } }
$s.log | ForEach-Object { Write-Host $_ }
if ($s.error) { throw "run failed: $($s.error)" }
$r = Invoke-RestMethod -Method Post "$B/api/export" -Body '{}' -ContentType "application/json"
$txt = Get-Content $r.path -Raw -Encoding UTF8
Write-Host $txt
if ($txt -notmatch "Where are you going") { throw "text missing" }
Stop-Process -Id $p.Id -Force
Write-Host "EXE SMOKE OK"
