# Run from the repository root on Windows x64 with the .NET 10 SDK.
$ErrorActionPreference = 'Stop'
$version = '2026.1117.0-lazer'
$sha = 'e0f0cc9ccf13a72f7220dc0b7252997e9a46b5d9c3509d5903d23b8bc98fa824'
New-Item -ItemType Directory -Force .cache | Out-Null
if (!(Test-Path .cache/lazer.zip)) {
    Invoke-WebRequest "https://github.com/ppy/osu/releases/download/$version/osulazer-$version-full.nupkg" -OutFile .cache/lazer.zip
}
if ((Get-FileHash .cache/lazer.zip).Hash -ne $sha) { throw 'Unexpected release digest' }
Expand-Archive .cache/lazer.zip .cache/lazer -Force
$env:DOTNET_CLI_HOME = "$pwd/.cache"
dotnet build native -o .cache/lazer/lib/app
if ($LASTEXITCODE) { throw 'Native build failed' }
