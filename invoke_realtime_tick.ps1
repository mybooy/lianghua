param()

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
python run_realtime_tick.py --execute --diagnose-network --ignore-cooldown-symbols --max-open-positions 3 --max-long-positions 2 --max-short-positions 2 --max-new-positions-per-cycle 2 --max-total-notional 300
