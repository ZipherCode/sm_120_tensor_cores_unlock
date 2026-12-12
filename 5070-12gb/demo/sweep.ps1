# sweep.ps1 -- check then rate every variant demo\sweep.py emitted; prints a sorted table (median TFLOP/s, host-timed, device-local buffers)
param([string]$Filter = '', [string]$Size = '24576 2304 2048', [int]$Reps = 40)
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path); Set-Location $root
$py = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
$kinds = & $py demo\sweep.py | Where-Object { $_ -match $Filter }
$res = foreach ($k in $kinds) {
    $c = & .\..\build\5070-12gb\tc_gemm.exe check $k 768 768 1024 | Select-String 'PASS|FAIL'
    if ("$c" -notmatch 'PASS') { [pscustomobject]@{ kind = $k; med = 0; best = 0; note = 'CHECK FAILED' }; continue }
    $r = & .\..\build\5070-12gb\tc_gemm.exe rate $k ($Size -split ' ') $Reps | Select-String 'best [\d.]+ ms = ([\d.]+) TFLOP/s, median [\d.]+ ms = ([\d.]+)'
    $m = $r.Matches[0]; [pscustomobject]@{ kind = $k; med = [double]$m.Groups[2].Value; best = [double]$m.Groups[1].Value; note = 'ok' }
    Write-Host ("{0,-28} {1,7:N1} {2,7:N1}" -f $k, [double]$m.Groups[2].Value, [double]$m.Groups[1].Value)
}
"`n=== sorted by median ==="; $res | Sort-Object med -Descending | Format-Table -AutoSize
