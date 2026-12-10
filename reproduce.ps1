[CmdletBinding()]
param(
    [switch]$Include4B,
    [string]$Python = ".\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
    $env:HF_HUB_DOWNLOAD_TIMEOUT = "150"
    function Invoke-Checked {
        param([string]$Program, [string[]]$Arguments)
        & $Program @Arguments
        if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
    }
    Invoke-Checked $Python @("-m", "pytest", "-q")
    Invoke-Checked $Python @("-m", "ds507.data")
    Invoke-Checked $Python @("-m", "ds507.baselines")
    Invoke-Checked $Python @("-m", "ds507.qwen", "--size", "0.6B", "--epochs", "1")
    if ($Include4B) {
        Invoke-Checked $Python @("-m", "ds507.qwen", "--size", "4B", "--quantized",
            "--epochs", "1", "--train-limit", "4096", "--train-batch", "8", "--accumulation", "4")
    }
    $evaluationArguments = @("-m", "ds507.evaluate", "--require-qwen")
    if (!$Include4B) { $evaluationArguments += "--core-only" }
    Invoke-Checked $Python $evaluationArguments
    Invoke-Checked $Python @("-m", "ds507.report")
    New-Item -ItemType Directory -Force output/pdf | Out-Null
    Invoke-Checked "tectonic" @("--keep-logs", "--outdir", "output/pdf", "report/ds507_final.tex")
}
finally {
    Pop-Location
}
