# live_smi.ps1 -- watch the tensor cores work, live, through nvidia-smi.
#   powershell -ExecutionPolicy Bypass -File demo\live_smi.ps1 [-Kernel fp8_w128x64x128e] [-Seconds 20] [-RefreshMs 500] [-IdleSeconds 3]
# What it does: samples nvidia-smi every -RefreshMs while the card is idle, then while build\5070-12gb\demo\proof.exe runs back-to-back GEMM launches
# for -Seconds (proof.exe sustain), then while it cools down; it redraws a dashboard in place each sample: utilization, SM clock,
# power, temperature, memory, and the GPU process row nvidia-smi shows for proof.exe. Ctrl+C stops it (proof.exe is stopped too).
# Needs: build\5070-12gb\ (built beforehand by the root live.cmd).
param(
    [string]$Kernel = 'fp8_w128x64x128e',   # any kernel proof.exe knows: fp8_w128x64x128e, f16_w128x64x64e, fp8, f16, ...
    [double]$Seconds = 20,                  # how long the load runs
    [int]$RefreshMs = 500,                  # the nvidia-smi sampling period (each sample costs ~50-150 ms of nvidia-smi itself)
    [double]$IdleSeconds = 3                # idle time sampled before and after the load
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'nvidia-smi not found (it ships with the NVIDIA driver)' }
$proof = Join-Path $here '..\..\build\5070-12gb\demo\proof.exe'
if (-not (Test-Path $proof)) { throw 'build\5070-12gb\demo\proof.exe is missing: run the root live.cmd, which builds first' }
if (-not (Test-Path "..\..\build\5070-12gb\bin\tc_gemm_$Kernel.spv")) { throw "build\5070-12gb\bin\tc_gemm_$Kernel.spv is missing: run the root run.cmd build first" }

$fields = 'name,utilization.gpu,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,memory.used,memory.total'
function Get-Sample {
    $c = ((nvidia-smi "--query-gpu=$fields" --format=csv,noheader,nounits) | Select-Object -First 1) -split ',\s*'
    $num = { param($s) $v = 0.0; if ([double]::TryParse($s, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$v)) { $v } else { 0.0 } }
    [pscustomobject]@{ name = $c[0]; util = & $num $c[1]; clk = & $num $c[2]; clkmax = & $num $c[3]; pwr = & $num $c[4]; pwrlim = & $num $c[5]
                       temp = & $num $c[6]; mem = & $num $c[7]; memtot = & $num $c[8] }
}
function Get-ProcRows {   # the rows of nvidia-smi's own process table that name proof.exe (the driver lists Vulkan processes, not only CUDA ones)
    nvidia-smi | Select-String 'proof\.exe' | ForEach-Object { $_.Line.Trim(' |') -replace '\s{2,}', '  ' }
}
function Bar([double]$v, [double]$max, [int]$w = 40) {
    $n = if ($max -gt 0) { [int][math]::Round([math]::Min(1.0, [math]::Max(0.0, $v / $max)) * $w) } else { 0 }
    '[' + ('#' * $n) + ('.' * ($w - $n)) + ']'
}

$out = Join-Path $env:TEMP 'live_smi_proof.txt'; Remove-Item $out -ErrorAction SilentlyContinue
$proc = $null; $phase = 'idle'; $t0 = Get-Date; $loadStart = $null; $loadEnd = $null
$peak = @{ util = 0.0; clk = 0.0; pwr = 0.0; temp = 0.0 }
$hist = New-Object System.Collections.Generic.List[double]
$histW = 60
$redirected = [Console]::IsOutputRedirected   # no console to redraw in place: print each sample as a block instead
$width = if ($redirected) { 100 } else { [math]::Max(80, [Console]::WindowWidth - 1) }
if (-not $redirected) { Clear-Host; [Console]::CursorVisible = $false }
try {
    while ($true) {
        $tick = Get-Date
        $el = ($tick - $t0).TotalSeconds
        if ($phase -eq 'idle' -and $el -ge $IdleSeconds) {
            $proc = Start-Process $proof -ArgumentList 'sustain', $Kernel, $Seconds -PassThru -NoNewWindow -RedirectStandardOutput $out
            $phase = 'load'; $loadStart = $tick
        } elseif ($phase -eq 'load' -and $proc.HasExited) {
            $phase = 'cooldown'; $loadEnd = $tick
        } elseif ($phase -eq 'cooldown' -and ($tick - $loadEnd).TotalSeconds -ge $IdleSeconds) { break }

        $s = Get-Sample
        $rows = if ($phase -eq 'load') { @(Get-ProcRows) } else { @() }
        if ($phase -eq 'load') { foreach ($k in 'util', 'clk', 'pwr', 'temp') { if ($s.$k -gt $peak[$k]) { $peak[$k] = $s.$k } } }
        $hist.Add($s.util); if ($hist.Count -gt $histW) { $hist.RemoveAt(0) }
        $spark = -join ($hist | ForEach-Object { ' _.-=+*#'[[int][math]::Min(7, [math]::Floor($_ / 12.5 + 0.0001))] })

        $label = switch ($phase) { 'idle' { 'IDLE (baseline)' } 'load' { "LOAD: proof.exe sustain $Kernel  ({0:N1} / {1:N0} s)" -f ($tick - $loadStart).TotalSeconds, $Seconds } 'cooldown' { 'COOLDOWN' } }
        $lines = @(
            "live nvidia-smi  |  $($s.name)  |  every $RefreshMs ms  |  t = {0:N1} s  |  Ctrl+C to stop" -f $el
            ''
            "  phase        $label"
            ''
            "  utilization  {0} {1,5:N0} %     peak {2:N0} %" -f (Bar $s.util 100), $s.util, $peak.util
            "  SM clock     {0} {1,5:N0} MHz   peak {2:N0} (max {3:N0})" -f (Bar $s.clk $s.clkmax), $s.clk, $peak.clk, $s.clkmax
            "  power        {0} {1,5:N0} W     peak {2:N0} (limit {3:N0})" -f (Bar $s.pwr $s.pwrlim), $s.pwr, $peak.pwr, $s.pwrlim
            "  temperature  {0} {1,5:N0} C     peak {2:N0}" -f (Bar $s.temp 100), $s.temp, $peak.temp
            "  memory       {0} {1,5:N0} MiB / {2:N0}" -f (Bar $s.mem $s.memtot), $s.mem, $s.memtot
            ''
            "  utilization history (oldest left): |$($spark.PadRight($histW))|"
            ''
            '  nvidia-smi process table, rows for proof.exe:'
        )
        if ($phase -ne 'load') { $lines += '    (proof.exe not running)' }
        elseif ($rows.Count -eq 0) { $lines += '    (not listed this sample: the driver lists it once the device is open)' }
        else { $lines += $rows | ForEach-Object { "    $_" } }
        $lines += ''; $lines += ''
        if (-not $redirected) { [Console]::SetCursorPosition(0, 0) }
        foreach ($l in $lines) { $l = [string]$l; if ($l.Length -gt $width) { $l = $l.Substring(0, $width) }; [Console]::WriteLine($l.PadRight($width)) }

        $left = $RefreshMs - ((Get-Date) - $tick).TotalMilliseconds
        if ($left -gt 0) { Start-Sleep -Milliseconds ([int]$left) }
    }
} finally {
    if (-not $redirected) { [Console]::CursorVisible = $true }
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force; "`nproof.exe stopped." }
}
''
'=== what proof.exe reported ==='
if (Test-Path $out) { Get-Content $out | Where-Object { $_ -match '\S' } }
"`n[live] peaks under load: utilization {0:N0} %, SM clock {1:N0} MHz, power {2:N0} W, temperature {3:N0} C" -f $peak.util, $peak.clk, $peak.pwr, $peak.temp
exit $(if ($proc) { $proc.ExitCode } else { 1 })
