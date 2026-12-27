$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $repoRoot
try {
    New-Item -ItemType Directory -Force -Path "target\release" | Out-Null

    Write-Host "Building handcraft-worker-avx2.exe (x86-64-v3)..."
    $env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
    cargo build --release -p handcraft-worker --target-dir target\worker-avx2
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item -Force "target\worker-avx2\release\handcraft-worker.exe" "target\release\handcraft-worker-avx2.exe"

    Write-Host "Building handcraft-worker-compat.exe (x86-64 baseline)..."
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    cargo build --release -p handcraft-worker --target-dir target\worker-compat
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item -Force "target\worker-compat\release\handcraft-worker.exe" "target\release\handcraft-worker-compat.exe"

    # The Vulkan GPU worker needs the Vulkan SDK (VULKAN_SDK); it is skipped when absent so
    # CPU-only iterations still work, but package-windows.ps1 requires the artifact.
    if ($env:VULKAN_SDK) {
        Write-Host "Building handcraft-worker-vulkan.exe (Vulkan GPU backend)..."
        # Pin the VS 2022 generator only when a VS 2022 instance exists; otherwise leave
        # CMAKE_GENERATOR unset so CMake uses its default. CI runners ship VS 2026, where
        # the "Visual Studio 17 2022" generator finds no instance and the build fails.
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        $vs2022 = @()
        if (Test-Path $vswhere) {
            $vs2022 = @(& $vswhere -products * -version "[17.0,18.0)" -property installationPath 2>$null)
        }
        if ($vs2022.Count -gt 0) {
            Write-Host "VS 2022 detected; pinning CMAKE_GENERATOR to it."
            $env:CMAKE_GENERATOR = "Visual Studio 17 2022"
        }
        cargo build --release -p handcraft-worker --features vulkan --target-dir target\worker-vulkan
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Copy-Item -Force "target\worker-vulkan\release\handcraft-worker.exe" "target\release\handcraft-worker-vulkan.exe"
    } else {
        Write-Warning "VULKAN_SDK is not set; skipping handcraft-worker-vulkan.exe (package-windows.ps1 will fail without it)."
    }

    Write-Host "Done: target\release\handcraft-worker-avx2.exe, handcraft-worker-compat.exe, and handcraft-worker-vulkan.exe (when VULKAN_SDK is set)"
}
finally {
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    Pop-Location
}
