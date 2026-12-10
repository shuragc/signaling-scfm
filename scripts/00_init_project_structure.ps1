<#
.SYNOPSIS
    Phase 0 Standardized Project Directory Bootstrapper (Idempotent, Native PowerShell 5.1).
    Creates the complete Phase 0 -> Phase 5 directory layout without modifying existing files.
#>
[CmdletBinding()]
param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

$StandardDirs = @(
    "configs",
    "configs\models",
    "configs\pathways",
    "data\manifest",
    "data\metadata\templates",
    "data\metadata\curated",
    "data\metadata\splits",
    "data\raw\cll",
    "data\raw\mpn",
    "data\raw\external_transfer",
    "data\non_sequencing\clinical_supplements",
    "data\non_sequencing\platform_annotations",
    "data\non_sequencing\priors_regulons_motifs",
    "data\non_sequencing\proteomics_pride_cll",
    "data\non_sequencing\rppa_depmap",
    "data\interim\atac_motifs",
    "data\interim\metacells",
    "data\processed\cll",
    "data\processed\mpn",
    "data\processed\external_transfer",
    "data\processed\multimodal",
    "docs",
    "models\pretrained\scgpt_whole_human",
    "models\pretrained\geneformer_v2",
    "models\lora_adapters\cll_bcr",
    "models\lora_adapters\mpn_jakstat",
    "models\cross_modal_clip",
    "src\signaling_scfm\io",
    "src\signaling_scfm\qc",
    "src\signaling_scfm\metadata",
    "src\signaling_scfm\splits",
    "src\signaling_scfm\baselines",
    "src\signaling_scfm\models",
    "src\signaling_scfm\alignment",
    "src\signaling_scfm\perturbation",
    "src\signaling_scfm\eval",
    "scripts",
    "notebooks",
    "results\phase0_qc\figures",
    "results\phase0_qc\tables",
    "results\phase1_cll_pilot\figures",
    "results\phase1_cll_pilot\tables",
    "results\phase1_benchmark\figures",
    "results\phase1_benchmark\tables",
    "results\phase2_lora\figures",
    "results\phase2_lora\tables",
    "results\phase3_alignment\figures",
    "results\phase3_alignment\tables",
    "results\phase4_validation\figures",
    "results\phase4_validation\tables",
    "tests",
    "logs"
)

$PythonPackages = @(
    "src\signaling_scfm",
    "src\signaling_scfm\io",
    "src\signaling_scfm\qc",
    "src\signaling_scfm\metadata",
    "src\signaling_scfm\splits",
    "src\signaling_scfm\baselines",
    "src\signaling_scfm\models",
    "src\signaling_scfm\alignment",
    "src\signaling_scfm\perturbation",
    "src\signaling_scfm\eval"
)

$GitKeepDirs = @(
    "data\raw",
    "data\non_sequencing",
    "data\interim",
    "data\processed",
    "models",
    "logs"
)

$created = 0; $existing = 0
foreach ($rel in $StandardDirs) {
    $full = Join-Path $ProjectRoot $rel
    if (Test-Path -LiteralPath $full) {
        $existing++
    } else {
        $created++
        if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $full | Out-Null }
        Write-Output "[CREATE] $rel"
    }
}

foreach ($pkg in $PythonPackages) {
    $initPath = Join-Path $ProjectRoot "$pkg\__init__.py"
    if (-not (Test-Path -LiteralPath $initPath)) {
        if (-not $DryRun) {
            Set-Content -LiteralPath $initPath -Value '"""Signaling-from-Biology-to-Transcriptomics package."""' -Encoding UTF8
        }
        Write-Output "[INIT]   $pkg\__init__.py"
    }
}

foreach ($gk in $GitKeepDirs) {
    $gkPath = Join-Path $ProjectRoot "$gk\.gitkeep"
    if (-not (Test-Path -LiteralPath $gkPath)) {
        if (-not $DryRun) { New-Item -ItemType File -Force -Path $gkPath | Out-Null }
    }
}

$mode = if ($DryRun) { "DRY-RUN" } else { "APPLIED" }
Write-Output "`n[$mode] Project root: $ProjectRoot"
Write-Output "Summary: $created directories created, $existing already existed (total spec: $($StandardDirs.Count))."
