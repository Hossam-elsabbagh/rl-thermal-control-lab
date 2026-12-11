$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$reference = Join-Path $root 'results/accuracy/boptest_reference'
$sourceCommit = 'e25894864610548f3f1b3be517f73efb83752b22'
$image = 'python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34'
$packages = @('fmpy==0.3.22', 'numpy==2.2.6', 'attrs==26.1.0', 'jinja2==3.1.6',
              'lark==1.3.1', 'lxml==6.2.1', 'msgpack==1.2.4', 'markupsafe==3.0.3')

New-Item -ItemType Directory -Force -Path $reference | Out-Null
$artifact = Join-Path $reference 'wrapped.fmu'
if (-not (Test-Path -LiteralPath $artifact)) {
    $fmuUrl = "https://raw.githubusercontent.com/ibpsa/project1-boptest/$sourceCommit/testcases/testcase1/models/wrapped.fmu"
    curl.exe --fail --location --silent --show-error "$fmuUrl" --output $artifact
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$sourceCommit | Set-Content (Join-Path $reference 'source_commit.txt')
$image | Set-Content (Join-Path $reference 'container_image.txt')

$wheels = Join-Path $env:TEMP 'rl-boptest-linux-wheels'
New-Item -ItemType Directory -Force -Path $wheels | Out-Null
py -3.11 -m pip download --dest $wheels --no-deps --only-binary=:all: --python-version 3.11 `
    --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 @packages
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$runtime = Join-Path $env:TEMP 'rl-boptest-linux-runtime'
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
$runtimeFiles = @(
    @{
        Name = 'libgfortran4.deb'
        Url = 'https://archive.ubuntu.com/ubuntu/pool/universe/g/gcc-7/libgfortran4_7.5.0-6ubuntu2_amd64.deb'
        Hash = '9191A744EA8E1CB877C26BFB1CB6EFA06305BE49C7053EECFEE5F1037A8005D5'
    },
    @{
        Name = 'libquadmath0.deb'
        Url = 'https://deb.debian.org/debian/pool/main/g/gcc-14/libquadmath0_14.2.0-19_amd64.deb'
        Hash = 'F5B51CF0ECE3EC3BB7494D0CDBFF3CE715AE00CFB2B6ED787F7DB91319D64A7B'
    }
)
foreach ($file in $runtimeFiles) {
    $local = Join-Path $runtime $file.Name
    if (-not (Test-Path -LiteralPath $local) -or (Get-FileHash -LiteralPath $local).Hash -ne $file.Hash) {
        curl.exe --fail --location --silent --show-error $file.Url --output $local
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if ((Get-FileHash -LiteralPath $local).Hash -ne $file.Hash) { throw "Unexpected hash for $($file.Name)" }
}

$driver = Join-Path $PSScriptRoot 'boptest_reference.py'
$installAndRun = 'set -e; dpkg-deb -x /runtime/libgfortran4.deb /tmp/runtime; dpkg-deb -x /runtime/libquadmath0.deb /tmp/runtime; export LD_LIBRARY_PATH=/tmp/runtime/usr/lib/x86_64-linux-gnu; python -m pip -q install --no-index --find-links /wheels /wheels/*.whl && python /driver.py /data/wrapped.fmu /data/reference_trace.csv'
docker run --rm --network none --mount "type=bind,source=$driver,target=/driver.py,readonly" `
    --mount "type=bind,source=$reference,target=/data" --mount "type=bind,source=$wheels,target=/wheels,readonly" `
    --mount "type=bind,source=$runtime,target=/runtime,readonly" `
    $image sh -c $installAndRun | Tee-Object -FilePath (Join-Path $reference 'reference_execution.txt')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location $root
try {
    & (Join-Path $root '.venv/Scripts/python.exe') -m scripts.compare_boptest
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

