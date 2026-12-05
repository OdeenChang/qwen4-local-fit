$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
& python "$scriptDir/qwen4_pro.py" @args
exit $LASTEXITCODE
