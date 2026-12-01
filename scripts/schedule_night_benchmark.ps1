# Registers a ONE-TIME Windows scheduled task that starts the overnight ARES benchmark runner
# about a minute from now. The runner itself waits until -StartAt while keeping the PC awake,
# so it does not depend on the Claude app staying open.
# Remove it afterwards with:  Unregister-ScheduledTask -TaskName "ARES Night Benchmark" -Confirm:$false
param(
    [string]$StartAt = "00:00",
    [string]$RunName = "",
    [string]$ExtraArgs = ""
)

$root = Split-Path -Parent $PSScriptRoot
$pyw = Join-Path $root ".venv\Scripts\pythonw.exe"
$script = Join-Path $root "scripts\night_benchmark.py"

if (-not $RunName) {
    $start = [datetime]::Today.Add([timespan]::Parse($StartAt))
    if ($start -le (Get-Date)) { $start = $start.AddDays(1) }
    $RunName = "night_" + $start.ToString("yyyyMMdd")
}

$argLine = "`"$script`" --run-name $RunName"
if ($StartAt) { $argLine += " --start-at $StartAt" }
if ($ExtraArgs) { $argLine += " $ExtraArgs" }

$action = New-ScheduledTaskAction -Execute $pyw -Argument $argLine -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 20) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName "ARES Night Benchmark" -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "One-time overnight ARES benchmark of all local Ollama models" -Force | Out-Null
Start-ScheduledTask -TaskName "ARES Night Benchmark"

Get-ScheduledTask -TaskName "ARES Night Benchmark" | Select-Object TaskName, State
"run name: $RunName"
"args: $argLine"
