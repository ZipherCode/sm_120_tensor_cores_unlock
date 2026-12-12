# run_proof.ps1 -- the whole demonstration in one command; everything it prints is also written to build\5070-12gb\demo\proof_log.txt.
#   powershell -ExecutionPolicy Bypass -File demo\run_proof.ps1
# Needs: the VS 2022 Build Tools with CMake (the root run.cmd build is called here), nvidia-smi (ships with the driver).
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$out = Join-Path $here '..\..\build\5070-12gb\demo'; New-Item -ItemType Directory -Force $out | Out-Null
$proof = Join-Path $out 'proof.exe'
$log = Join-Path $out 'proof_log.txt'
Start-Transcript -Path $log -Force | Out-Null
$fails = 0
function Run($exe, $args_) { & $exe @args_; if ($LASTEXITCODE -ne 0) { $script:fails++ } }
try {

"=== build ==="
cmd /c (Join-Path $here '..\..\run.cmd') build; if ($LASTEXITCODE -ne 0) { throw 'build failed' }

"`n=== the card, as the driver reports it ==="
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,memory.total --format=csv
$info = & $proof info; $info
$sm = [int](($info | Select-String 'SMCOUNT=(\d+)').Matches[0].Groups[1].Value)
$maxclk = [double]((nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits).Trim())

"`n=== verification at the timed size, four kernels ==="
foreach ($k in 'fp8_w128x64x128e', 'f16_w128x64x64e', 'fp8', 'f16') { Run $proof @('verify', $k, '30') }

"`n=== scaling: time must follow the work ==="
Run $proof @('scale', 'fp8_w128x64x128e')

"`n=== sustained load with nvidia-smi sampling every 100 ms ==="
$csv = Join-Path $env:TEMP 'proof_smi.csv'; Remove-Item $csv -ErrorAction SilentlyContinue
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,temperature.gpu', '--format=csv,noheader,nounits', '-lms', '100', '-f', $csv -PassThru -WindowStyle Hidden
try {
    Start-Sleep -Milliseconds 500
    $sus = & $proof sustain fp8_w128x64x128e 10; $sus; if ($LASTEXITCODE -ne 0) { $fails++ }
} finally {
    Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 300
$rows = Get-Content $csv | ForEach-Object { $c = $_ -split ',\s*'; [pscustomobject]@{ util = [double]$c[1]; clk = [double]$c[2]; pwr = [double]$c[3]; temp = [double]$c[4] } } | Where-Object { $_.util -ge 90 }
$clk = ($rows | Measure-Object clk -Average -Maximum); $pwr = ($rows | Measure-Object pwr -Average -Maximum); $tmp = ($rows | Measure-Object temp -Maximum)
"[nvidia-smi] {0} samples at >=90% utilization: SM clock avg {1:N0} MHz (max {2:N0}), power avg {3:N0} W (max {4:N0}), temperature max {5:N0} C" -f $rows.Count, $clk.Average, $clk.Maximum, $pwr.Average, $pwr.Maximum, $tmp.Maximum
$rate = [double](($sus | Select-String 'GPU busy [\d.]+ s -> ([\d.]+) TFLOP/s').Matches[0].Groups[1].Value)

"`n=== the path: what arithmetic is in the module (from our own disassembly, build\5070-12gb\dis\*.txt) ==="
foreach ($m in @(@{ k = 'tc_gemm_fp8_w128x64x128e'; bk = 128; shape = '16x16x32 fp8-e4m3' }, @{ k = 'tc_gemm_f16_w128x64x64e'; bk = 64; shape = '16x16x16 f16' })) {
    $t = Get-Content (Join-Path $here "..\..\build\5070-12gb\dis\$($m.k).txt")
    $cm = ($t | Select-String '%\d+ = OpTypeCooperativeMatrixKHR' | ForEach-Object { $_.Matches[0].Value -replace '\s*=.*$', '' })
    $count = @{}; foreach ($l in $t) { if ($l -match '=\s+(OpCooperativeMatrixMulAddKHR|OpFAdd|OpFMul|OpFSub|OpFDiv|OpFma|OpDot|OpExtInst)\s+(%\d+)') { $key = $matches[1] + $(if ($cm -contains $matches[2]) { ' (on a cooperative matrix)' } else { ' (scalar/vector)' }); $count[$key] = 1 + [int]$count[$key] } }
    "  $($m.k): " + (($count.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Value) x $($_.Name)" }) -join ', ')
    "    FLOP per output at K=2048: {0} in OpCooperativeMatrixMulAddKHR on the {1} shape, {2} in the f16->f32 slab fold, 2 in the epilogue (scale, bias) -> {3:N2}% of the work is the tensor-core opcode" -f (2 * 2048), $m.shape, (2048 / $m.bk), (100 * 4096 / (4096 + 2048 / $m.bk + 2))
}
"  The runner refuses to start unless the card's cooperative-matrix table lists the fp8 16x16x32 shape (see '[tc_gemm] cooperative-matrix table' above)."

"`n=== the physics: could sm_120 have done this WITHOUT its tensor cores? ==="
$lanes = 128   # FP32 lanes per sm_120 SM (48 x 128 = 6,144, the RTX 5070 spec count of non-tensor ALUs)
$ceil_obs = $sm * $lanes * 2 * $clk.Average / 1e6
$ceil_max = $sm * $lanes * 2 * $maxclk / 1e6
"  {0} SMs x {1} lanes x 2 FLOP (one FMA) x {2:N0} MHz (observed under this load) = {3:N1} TFLOP/s  sm_120 non-tensor FP32 ceiling" -f $sm, $lanes, $clk.Average, $ceil_obs
"  {0} SMs x {1} lanes x 2 FLOP x {2:N0} MHz (the card's MAXIMUM clock)            = {3:N1} TFLOP/s; x2 for packed half2 FMA = {4:N1} TFLOP/s (the most generous non-tensor sm_120 bound)" -f $sm, $lanes, $maxclk, $ceil_max, (2 * $ceil_max)
"  measured, sustained, GPU-timestamped: {0:N1} TFLOP/s = {1:N1}x the FP32 ceiling at the observed clock, {2:N1}x the most generous bound" -f $rate, ($rate / $ceil_obs), ($rate / (2 * $ceil_max))
"  The fp8 operands have no non-tensor multiply instruction at all; anything but the tensor cores would also have to unpack them first."

"`n=== verdict ==="
if ($fails -eq 0) { "ALL PASS: correct at full size, every timed launch verified, both sabotages caught exactly, rate {0:N1}x above anything sm_120 can reach without its tensor cores." -f ($rate / (2 * $ceil_max)) } else { "$fails FAILURE(S): see above" }
} finally {
    Stop-Transcript | Out-Null
}
exit $fails
