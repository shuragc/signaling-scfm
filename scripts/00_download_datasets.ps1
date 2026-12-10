$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LogFile = Join-Path $ProjectRoot "data\manifest\download_datasets.log"

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Output $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Download-FileSafe {
    param(
        [string]$Url,
        [string]$DestRelPath,
        [string]$Label
    )
    $dest = Join-Path $ProjectRoot $DestRelPath
    $dir = Split-Path -Parent $dest
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    if ((Test-Path -LiteralPath $dest) -and ((Get-Item -LiteralPath $dest).Length -gt 0)) {
        $szMB = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 2)
        Write-Log "SKIP (exists, ${szMB} MB): $Label -> $DestRelPath"
        return $true
    }
    $part = "$dest.part"
    Write-Log "START: $Label ($Url)"
    $hasPart = (Test-Path -LiteralPath $part) -and ((Get-Item -LiteralPath $part).Length -gt 0)
    if ($hasPart) {
        $args = @("-fSL", "--ssl-no-revoke", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30", "--max-time", "3600", "-C", "-", "-o", $part, $Url)
    } else {
        $args = @("-fSL", "--ssl-no-revoke", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30", "--max-time", "3600", "-o", $part, $Url)
    }
    & curl.exe @args
    $code = $LASTEXITCODE
    if ($code -ne 0 -and $hasPart) {
        # Retry once without -C - in case server rejects Range header
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue }
        Write-Log "RETRY (fresh): $Label (previous exit=$code)"
        $args2 = @("-fSL", "--ssl-no-revoke", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30", "--max-time", "3600", "-o", $part, $Url)
        & curl.exe @args2
        $code = $LASTEXITCODE
    }
    if ($code -eq 0 -and (Test-Path -LiteralPath $part) -and ((Get-Item -LiteralPath $part).Length -gt 0)) {
        Move-Item -LiteralPath $part -Destination $dest -Force
        $szMB = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 2)
        Write-Log "DONE (${szMB} MB): $Label -> $DestRelPath"
        return $true
    } else {
        Write-Log "FAIL (exit=$code): $Label ($Url)"
        return $false
    }
}

# Ordered from smaller/faster cohorts first to large scRNA matrices last
$Items = @(
    # ==================== CLL CORE & STIMULATION COHORTS ====================
    @{ Label="CLL GSE21029 series_matrix (LN/BM/PB paired)"; Rel="data\raw\cll\GSE21029\GSE21029_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE21nnn/GSE21029/matrix/GSE21029_series_matrix.txt.gz" },
    @{ Label="CLL GSE39411 series_matrix (in vitro anti-IgM microarray)"; Rel="data\raw\cll\GSE39411\GSE39411_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39411/matrix/GSE39411_series_matrix.txt.gz" },
    @{ Label="CLL GSE130385 series_matrix (in vitro anti-IgM RNA-seq)"; Rel="data\raw\cll\GSE130385\GSE130385_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130385/matrix/GSE130385_series_matrix.txt.gz" },
    @{ Label="CLL GSE130385 raw counts (in vitro anti-IgM RNA-seq)"; Rel="data\raw\cll\GSE130385\GSE130385_Raw_counts.csv.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130385/suppl/GSE130385_Raw_counts.csv.gz" },
    @{ Label="CLL GSE52774 series_matrix (BCR triggering mRNA)"; Rel="data\raw\cll\GSE52774\GSE52774_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE52nnn/GSE52774/matrix/GSE52774_series_matrix.txt.gz" },
    @{ Label="CLL GSE39671 series_matrix (untreated TTFT/IGHV)"; Rel="data\raw\cll\GSE39671\GSE39671_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39671/matrix/GSE39671_series_matrix.txt.gz" },
    @{ Label="CLL GSE50006 series_matrix (CLL vs normal CD19+)"; Rel="data\raw\cll\GSE50006\GSE50006_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50006/matrix/GSE50006_series_matrix.txt.gz" },
    @{ Label="CLL GSE111014 series_matrix (BTKi scRNA metadata)"; Rel="data\raw\cll\GSE111015_Rendeiro\GSE111014_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111014/matrix/GSE111014_series_matrix.txt.gz" },
    @{ Label="CLL GSE111013 series_matrix (BTKi paired ATAC metadata)"; Rel="data\raw\cll\GSE111015_Rendeiro\GSE111013_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111013/matrix/GSE111013_series_matrix.txt.gz" },
    @{ Label="CLL GSE111013 filelist (ATAC BigWig inventory)"; Rel="data\raw\cll\GSE111015_Rendeiro\GSE111013_filelist.txt"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111013/suppl/filelist.txt" },
    @{ Label="CLL GSE152469 series_matrix (Cadot ibrutinib CITE-seq)"; Rel="data\raw\cll\GSE152469\GSE152469_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152469/matrix/GSE152469_series_matrix.txt.gz" },
    @{ Label="CLL GSE152469 RAW.tar (ibrutinib CITE-seq 24MB)"; Rel="data\raw\cll\GSE152469\GSE152469_RAW.tar"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152469/suppl/GSE152469_RAW.tar" },

    # ==================== MPN BULK & SMALL/MEDIUM COHORTS ====================
    @{ Label="MPN GSE54644 series_matrix (MPN patients n=104)"; Rel="data\raw\mpn\GSE54644_GSE54645\GSE54644_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE54nnn/GSE54644/matrix/GSE54644_series_matrix.txt.gz" },
    @{ Label="MPN GSE54645 series_matrix (HEL cell lines JAKi n=12)"; Rel="data\raw\mpn\GSE54644_GSE54645\GSE54645_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE54nnn/GSE54645/matrix/GSE54645_series_matrix.txt.gz" },
    @{ Label="MPN GSE136335 series_matrix (CD34+ JAK2V617F vs HD)"; Rel="data\raw\mpn\GSE136335\GSE136335_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE136nnn/GSE136335/matrix/GSE136335_series_matrix.txt.gz" },
    @{ Label="MPN GSE229712 series_matrix (clinical JAKi profiling)"; Rel="data\raw\mpn\GSE229712\GSE229712_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229712/matrix/GSE229712_series_matrix.txt.gz" },
    @{ Label="MPN GSE229712 gene_counts (clinical JAKi profiling)"; Rel="data\raw\mpn\GSE229712\GSE229712_JAKi_all.gene_counts.tsv.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229712/suppl/GSE229712_JAKi_all.gene_counts.tsv.gz" },
    @{ Label="MPN GSE190517 series_matrix (DUSP6 JAKi resistance RNA-seq)"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE190517_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190517/matrix/GSE190517_series_matrix.txt.gz" },
    @{ Label="MPN GSE190517 HEL persistent raw counts"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE190517_HEL_persistent_raw_counts.tsv.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190517/suppl/GSE190517_HEL_persistent_raw_counts.tsv.gz" },
    @{ Label="MPN GSE190517 HEL BCI treatment raw counts"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE190517_HEL_BCItreatment_raw_counts.tsv.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190517/suppl/GSE190517_HEL_BCItreatment_raw_counts.tsv.gz" },
    @{ Label="MPN GSE190517 HEL BID1870 treatment raw counts"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE190517_HEL_BID1870treatment_raw_counts.tsv.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190517/suppl/GSE190517_HEL_BID1870treatment_raw_counts.tsv.gz" },
    @{ Label="MPN GSE214360 series_matrix (DUSP6 JAKi microarray)"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE214360_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214360/matrix/GSE214360_series_matrix.txt.gz" },
    @{ Label="MPN GSE214360 Microarray normalized xlsx"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE214360_Microarray_normalized.xlsx"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214360/suppl/GSE214360_Microarray_normalized.xlsx" },
    @{ Label="MPN GSE122198 series_matrix (3'-TARGET-seq)"; Rel="data\raw\mpn\GSE105454_TARGETseq\GSE122198_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE122nnn/GSE122198/matrix/GSE122198_series_matrix.txt.gz" },
    @{ Label="MPN GSE122198 3'-TARGET-seq counts (32MB)"; Rel="data\raw\mpn\GSE105454_TARGETseq\GSE122198_Rodriguez-Meira_et.al_3TARGET_counts.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE122nnn/GSE122198/suppl/GSE122198_Rodriguez-Meira_et.al_3TARGET_counts.txt.gz" },
    @{ Label="MPN GSE105452 series_matrix (FL-TARGET-seq patients)"; Rel="data\raw\mpn\GSE105454_TARGETseq\GSE105452_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE105nnn/GSE105452/matrix/GSE105452_series_matrix.txt.gz" },
    @{ Label="MPN GSE105452 FL-TARGET-seq RPKM (11MB)"; Rel="data\raw\mpn\GSE105454_TARGETseq\GSE105452_Rodriguez-Meira_et.al_RPKM_FLTARGETseq.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE105nnn/GSE105452/suppl/GSE105452_Rodriguez-Meira_et.al_RPKM_FLTARGETseq.txt.gz" },
    @{ Label="MPN GSE105451 TARGET-seq cell line validation RPKM (7.4MB)"; Rel="data\raw\mpn\GSE105454_TARGETseq\GSE105451_Rodriguez-Meira_et.al_RPKM.VALIDATION.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE105nnn/GSE105451/suppl/GSE105451_Rodriguez-Meira_et.al_RPKM.VALIDATION.txt.gz" },

    # ==================== EXTERNAL ANCHORS & CROSS-DISEASE TRANSFER ====================
    @{ Label="Anchor GSE186294 series_matrix GPL18573 (human rhEPO)"; Rel="data\raw\external_transfer\GSE186294_EPO\GSE186294-GPL18573_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186294/matrix/GSE186294-GPL18573_series_matrix.txt.gz" },
    @{ Label="Anchor GSE186294 series_matrix GPL28038 (human rhEPO)"; Rel="data\raw\external_transfer\GSE186294_EPO\GSE186294-GPL28038_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186294/matrix/GSE186294-GPL28038_series_matrix.txt.gz" },
    @{ Label="Anchor GSE186294 Illumina raw counts (human rhEPO)"; Rel="data\raw\external_transfer\GSE186294_EPO\GSE186294_Illumina_RNAseq_raw_counts_EnsemblID.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186294/suppl/GSE186294_Illumina_RNAseq_raw_counts_EnsemblID.txt.gz" },
    @{ Label="Anchor GSE186294 DNBseq raw counts (human rhEPO)"; Rel="data\raw\external_transfer\GSE186294_EPO\GSE186294_DNBseq_raw_counts_EnsemblID.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186294/suppl/GSE186294_DNBseq_raw_counts_EnsemblID.txt.gz" },
    @{ Label="Transfer GSE47927 series_matrix (CML CD34+ BCR-ABL/STAT5)"; Rel="data\raw\external_transfer\GSE47927_CML\GSE47927_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE47nnn/GSE47927/matrix/GSE47927_series_matrix.txt.gz" },

    # ==================== MPN LARGE SINGLE-CELL MATRICES ====================
    @{ Label="MPN GSE226340 series_matrix GPL18573"; Rel="data\raw\mpn\GSE226340\GSE226340-GPL18573_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/matrix/GSE226340-GPL18573_series_matrix.txt.gz" },
    @{ Label="MPN GSE226340 series_matrix GPL20301"; Rel="data\raw\mpn\GSE226340\GSE226340-GPL20301_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/matrix/GSE226340-GPL20301_series_matrix.txt.gz" },
    @{ Label="MPN GSE226340 series_matrix GPL20795"; Rel="data\raw\mpn\GSE226340\GSE226340-GPL20795_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/matrix/GSE226340-GPL20795_series_matrix.txt.gz" },
    @{ Label="MPN GSE226340 README sample annotations"; Rel="data\raw\mpn\GSE226340\GSE226340_README_sample_annotations.txt"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/suppl/GSE226340_README_sample_annotations.txt" },
    @{ Label="MPN GSE226340 raw gene counts 19221 cells (152MB)"; Rel="data\raw\mpn\GSE226340\GSE226340_raw_gene_count_19221_cells.mtx.rdata.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/suppl/GSE226340_raw_gene_count_19221_cells.mtx.rdata.gz" },
    @{ Label="MPN GSE226340 normalized expr 19221 cells (168MB)"; Rel="data\raw\mpn\GSE226340\GSE226340_normalised_gene_expression_19221_cells.mtx.rdata.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE226nnn/GSE226340/suppl/GSE226340_normalised_gene_expression_19221_cells.mtx.rdata.gz" },

    @{ Label="MPN GSE117824 series_matrix GPL16791 (GoT scRNA)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117824-GPL16791_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117824/matrix/GSE117824-GPL16791_series_matrix.txt.gz" },
    @{ Label="MPN GSE117824 series_matrix GPL22245 (GoT scRNA)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117824-GPL22245_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117824/matrix/GSE117824-GPL22245_series_matrix.txt.gz" },
    @{ Label="MPN GSE117825 series_matrix GPL15520 (GoT amplicon)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117825-GPL15520_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117825/matrix/GSE117825-GPL15520_series_matrix.txt.gz" },
    @{ Label="MPN GSE117825 series_matrix GPL16791 (GoT amplicon)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117825-GPL16791_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117825/matrix/GSE117825-GPL16791_series_matrix.txt.gz" },
    @{ Label="MPN GSE117825 series_matrix GPL22245 (GoT amplicon)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117825-GPL22245_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117825/matrix/GSE117825-GPL22245_series_matrix.txt.gz" },
    @{ Label="MPN GSE117826 filelist (GoT)"; Rel="data\raw\mpn\GSE117826_GoT\filelist.txt"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117826/suppl/filelist.txt" },
    @{ Label="MPN GSE117826 RAW.tar (GoT 10x + CALR/JAK2 genotypes, 360MB)"; Rel="data\raw\mpn\GSE117826_GoT\GSE117826_RAW.tar"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117826/suppl/GSE117826_RAW.tar" },

    @{ Label="MPN GSE214914 series_matrix (JAKi resistance/sAML scRNA)"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE214914_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214914/matrix/GSE214914_series_matrix.txt.gz" },
    @{ Label="MPN GSE214914 filelist"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE214914_filelist.txt"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214914/suppl/filelist.txt" },
    @{ Label="MPN GSE214914 RAW.tar (JAKi resistance scRNA, 527MB)"; Rel="data\raw\mpn\GSE214361_DUSP6_JAKi\GSE214914_RAW.tar"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214914/suppl/GSE214914_RAW.tar" },

    @{ Label="MPN GSE144568 series_matrix GPL16791 (MF HSPC)"; Rel="data\raw\mpn\GSE144568\GSE144568-GPL16791_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144568/matrix/GSE144568-GPL16791_series_matrix.txt.gz" },
    @{ Label="MPN GSE144568 series_matrix GPL24676 (MF HSPC)"; Rel="data\raw\mpn\GSE144568\GSE144568-GPL24676_series_matrix.txt.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144568/matrix/GSE144568-GPL24676_series_matrix.txt.gz" },
    @{ Label="MPN GSE144568 cell_information.rdata.gz (MF HSPC, 4MB)"; Rel="data\raw\mpn\GSE144568\GSE144568_cell_information.rdata.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144568/suppl/GSE144568_cell_information.rdata.gz" },
    @{ Label="MPN GSE144568 UMI_count.rdata.gz (MF HSPC, 783MB)"; Rel="data\raw\mpn\GSE144568\GSE144568_UMI_count.rdata.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144568/suppl/GSE144568_UMI_count.rdata.gz" }
)

$ok = 0; $fail = 0
foreach ($it in $Items) {
    if (Download-FileSafe -Url $it.Url -DestRelPath $it.Rel -Label $it.Label) { $ok++ } else { $fail++ }
}
Write-Log "=== DATASETS DOWNLOAD SUMMARY: OK=$ok, FAIL=$fail (Total=$($Items.Count)) ==="
if ($fail -gt 0) { exit 1 }
