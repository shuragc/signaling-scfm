$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LogFile = Join-Path $ProjectRoot "data\manifest\download_non_sequencing.log"

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Output $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Download-FileSafe {
    param(
        [string]$Url,
        [string]$DestRelPath,
        [string]$Label,
        [string]$FallbackUrl = ""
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
    $urls = @($Url)
    if ($FallbackUrl) { $urls += $FallbackUrl }

    foreach ($u in $urls) {
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue }
        # Try via local proxy first (fastest for GitHub/Broad/PRIDE HTTP/OmniPath/JASPAR), fallback to direct
        $args = @("-fSL", "-x", "http://127.0.0.1:10080", "--ssl-no-revoke", "--retry", "3", "--retry-delay", "3", "--connect-timeout", "25", "--max-time", "1800", "-o", $part, $u)
        & curl.exe @args
        if ($LASTEXITCODE -ne 0) {
            if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue }
            Write-Log "PROXY WARN (exit=$LASTEXITCODE), trying direct on $u"
            $args2 = @("-fSL", "--ssl-no-revoke", "--retry", "3", "--retry-delay", "3", "--connect-timeout", "25", "--max-time", "1800", "-o", $part, $u)
            & curl.exe @args2
        }
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $part) -and ((Get-Item -LiteralPath $part).Length -gt 0)) {
            Move-Item -LiteralPath $part -Destination $dest -Force
            $szMB = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 2)
            Write-Log "DONE (${szMB} MB): $Label -> $DestRelPath"
            return $true
        } else {
            Write-Log "WARN (exit=$LASTEXITCODE) on $u"
        }
    }
    Write-Log "FAIL: $Label"
    return $false
}

$Items = @(
    # ==================== 1. DEPMAP / CCLE RPPA + PAIRED RNA & METADATA ====================
    @{ Label="CCLE RPPA phospho/protein matrix (1.9MB)"; Rel="data\non_sequencing\rppa_depmap\CCLE_RPPA_20180123.csv"; Url="https://data.broadinstitute.org/ccle/CCLE_RPPA_20180123.csv" },
    @{ Label="CCLE RPPA antibody annotation"; Rel="data\non_sequencing\rppa_depmap\CCLE_RPPA_Ab_info_20180123.csv"; Url="https://data.broadinstitute.org/ccle/CCLE_RPPA_Ab_info_20180123.csv" },
    @{ Label="CCLE cell line lineage/disease annotations"; Rel="data\non_sequencing\rppa_depmap\Cell_lines_annotations_20181226.txt"; Url="https://data.broadinstitute.org/ccle/Cell_lines_annotations_20181226.txt" },
    @{ Label="CCLE paired RNA-seq RSEM TPM (66MB)"; Rel="data\non_sequencing\rppa_depmap\CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz"; Url="https://data.broadinstitute.org/ccle/CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz" },

    # ==================== 2. PRIDE CLL PROTEOMICS & PTM/PHOSPHOPROTEOMICS ====================
    # Meier-Abt et al. Blood/NatComm 2021 (PXD022198 + PXD022216) — use HTTP via proxy (verified working; schannel fails HTTPS)
    @{ Label="PRIDE PXD022198 sample annotation"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022198\Annotation_file.csv"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/Annotation_file.csv"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/Annotation_file.csv" },
    @{ Label="PRIDE PXD022198 CD19-selected ProteinQuant (18MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022198\20210117_p3254_o23722_CD19selected_Library_ProteinQuant_Report.csv"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20210117_p3254_o23722_CD19selected_Library_ProteinQuant_Report.csv"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20210117_p3254_o23722_CD19selected_Library_ProteinQuant_Report.csv" },
    @{ Label="PRIDE PXD022198 hybrid library ProteinQuant (12MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022198\20201207_p3254_o20368_hybrid_library_min2proteotypicPeptides_ProteinQuant_normalReport.csv"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20201207_p3254_o20368_hybrid_library_min2proteotypicPeptides_ProteinQuant_normalReport.csv"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20201207_p3254_o20368_hybrid_library_min2proteotypicPeptides_ProteinQuant_normalReport.csv" },
    @{ Label="PRIDE PXD022198 CLL library ProteinQuant (11MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022198\20201112_p3254_o23219_CLLsample_library_ProteinQuant_Report.csv"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20201112_p3254_o23219_CLLsample_library_ProteinQuant_Report.csv"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022198/20201112_p3254_o23219_CLLsample_library_ProteinQuant_Report.csv" },

    @{ Label="PRIDE PXD022216 timsTOF annotation"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022216\Annotation_file_timsTOF.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022216/Annotation_file_timsTOF.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022216/Annotation_file_timsTOF.txt" },
    @{ Label="PRIDE PXD022216 timsTOF Protein long table (55MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD022216\20200727_104510_200725_cll_diaPASEF_direct_Report_Protein_long.tsv"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022216/20200727_104510_200725_cll_diaPASEF_direct_Report_Protein_long.tsv"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2021/09/PXD022216/20200727_104510_200725_cll_diaPASEF_direct_Report_Protein_long.tsv" },

    # Herbst et al. NatComm 2022 (PXD028936: Proteogenomics + PTM/Phospho!)
    @{ Label="PRIDE PXD028936 TMT sample table"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\TMTchannels_Sample_table.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/TMTchannels_Sample_table.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/TMTchannels_Sample_table.txt" },
    @{ Label="PRIDE PXD028936 SEARCH description"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\SEARCHfiles_description.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/SEARCHfiles_description.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/SEARCHfiles_description.txt" },
    @{ Label="PRIDE PXD028936 proteins_table (17MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\proteins_table.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/proteins_table.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/proteins_table.txt" },
    @{ Label="PRIDE PXD028936 symbols_table (16MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\symbols_table.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/symbols_table.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/symbols_table.txt" },
    @{ Label="PRIDE PXD028936 ptm_peptidetable (phospho/PTM, 16MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\ptm_peptidetable.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/ptm_peptidetable.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/ptm_peptidetable.txt" },
    @{ Label="PRIDE PXD028936 ptm_psmtable (phospho/PTM PSM, 50MB)"; Rel="data\non_sequencing\proteomics_pride_cll\PXD028936\ptm_psmtable.txt"; Url="http://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/ptm_psmtable.txt"; Fallback="ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2022/10/PXD028936/ptm_psmtable.txt" },

    # ==================== 3. CLINICAL & EXPERIMENTAL SUPPLEMENTS (RENDEIRO 2020) ====================
    @{ Label="Rendeiro2020 clinical.csv"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\clinical.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/clinical.csv" },
    @{ Label="Rendeiro2020 annotation.csv (ATAC+scRNA sample map)"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\annotation.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/annotation.csv" },
    @{ Label="Rendeiro2020 FACS cell_type quantification"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\facs.cell_type.quantification.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/facs.cell_type.quantification.csv" },
    @{ Label="Rendeiro2020 FACS expression quantification"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\facs.expression.quantification.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/facs.expression.quantification.csv" },
    @{ Label="Rendeiro2020 CellMarkers.csv"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\CellMarkers.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/CellMarkers.csv" },
    @{ Label="Rendeiro2020 Marker_gene_list_for_single_cell_analysis.csv"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\Marker_gene_list_for_single_cell_analysis.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/Marker_gene_list_for_single_cell_analysis.csv" },
    @{ Label="Rendeiro2020 merge_table.csv"; Rel="data\non_sequencing\clinical_supplements\Rendeiro2020_GSE111015\merge_table.csv"; Url="https://raw.githubusercontent.com/epigen/cll-ibrutinib_time/master/metadata/merge_table.csv" },

    # ==================== 4. PRIOR KNOWLEDGE, TF REGULONS & ATAC MOTIFS ====================
    @{ Label="OmniPath CollecTRI human TF-target regulons"; Rel="data\non_sequencing\priors_regulons_motifs\collectri_human_omnipath.tsv"; Url="https://omnipathdb.org/interactions?datasets=collectri&organisms=9606&genesymbols=yes&fields=sources,references&format=tsv" },
    @{ Label="OmniPath DoRothEA (A-D) human TF-target regulons"; Rel="data\non_sequencing\priors_regulons_motifs\dorothea_AD_human_omnipath.tsv"; Url="https://omnipathdb.org/interactions?datasets=dorothea&dorothea_levels=A,B,C,D&organisms=9606&genesymbols=yes&fields=sources,references,dorothea_level&format=tsv" },
    @{ Label="JASPAR 2024 CORE vertebrates non-redundant MEME"; Rel="data\non_sequencing\priors_regulons_motifs\JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"; Url="https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt" },
    @{ Label="JASPAR 2024 CORE vertebrates non-redundant JASPAR"; Rel="data\non_sequencing\priors_regulons_motifs\JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"; Url="https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt" },
    @{ Label="MSigDB C2 PID canonical pathways GMT"; Rel="data\non_sequencing\priors_regulons_motifs\c2.cp.pid.v2024.1.Hs.symbols.gmt"; Url="https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.pid.v2024.1.Hs.symbols.gmt" },
    @{ Label="MSigDB C2 KEGG MEDICUS pathways GMT"; Rel="data\non_sequencing\priors_regulons_motifs\c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt"; Url="https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt" },
    @{ Label="MSigDB C2 KEGG legacy pathways GMT"; Rel="data\non_sequencing\priors_regulons_motifs\c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt"; Url="https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt" },

    # ==================== 5. MISSING MICROARRAY PLATFORM ANNOTATIONS (GPL) ====================
    @{ Label="GEO GPL4685 annotation (GSE54644/GSE54645)"; Rel="data\non_sequencing\platform_annotations\GPL4685.annot.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL4nnn/GPL4685/annot/GPL4685.annot.gz" },
    @{ Label="GEO GPL6480 annotation (GSE52774)"; Rel="data\non_sequencing\platform_annotations\GPL6480.annot.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6480/annot/GPL6480.annot.gz" },
    @{ Label="GEO GPL17586 platform table (GSE136335 HTA-2.0)"; Rel="data\non_sequencing\platform_annotations\GPL17586_family.soft.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL17nnn/GPL17586/soft/GPL17586_family.soft.gz" },
    @{ Label="GEO GPL16686 platform table (GSE214360 HuGene-2.0-st)"; Rel="data\non_sequencing\platform_annotations\GPL16686_family.soft.gz"; Url="https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL16nnn/GPL16686/soft/GPL16686_family.soft.gz" }
)

$ok = 0; $fail = 0
foreach ($it in $Items) {
    $fb = if ($it.ContainsKey("Fallback")) { $it.Fallback } else { "" }
    if (Download-FileSafe -Url $it.Url -DestRelPath $it.Rel -Label $it.Label -FallbackUrl $fb) { $ok++ } else { $fail++ }
}
Write-Log "=== NON-SEQUENCING DOWNLOAD SUMMARY: OK=$ok, FAIL=$fail (Total=$($Items.Count)) ==="
if ($fail -gt 0) { exit 1 }
