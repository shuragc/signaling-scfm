# Phase 0 元数据采集词典与防泄漏规范

为保证 **Phase 1（盲区诊断）→ Phase 2（去混杂 LoRA）→ Phase 3（跨模态 CLIP 对齐）→ Phase 4（跨病种与临床转化）** 零数据泄漏、混杂完全可控，本项目采用 **5 张关系型元数据表**，以 `global_patient_id` 为唯一防泄漏主键。

---

## 1. 五表关系结构

```text
cohort_registry.tsv (cohort_id)
        │ 1:N
        ▼
patient_metadata.tsv (global_patient_id, duplicate_donor_check_group, split_partition)  ◀── 唯一切分真源
        │ 1:N                                    │ 1:N
        ▼                                        ▼
sample_anchor_metadata.tsv (sample_id)    multimodal_pairing.tsv (pair_id)
        │ 1:N
        ▼
AnnData.obs (cell_obs_schema.tsv)
```

> **核心铁律**：
> 1. **切分只允许在 `patient_metadata.tsv` 中分配**，所有样本表（`sample_anchor_metadata.tsv`）、多组学配对表（`multimodal_pairing.tsv`）与单细胞 `.h5ad`（`obs["split_partition"]`）**只能只读继承**，严禁在细胞级或样本级做随机 `train_test_split`。
> 2. **跨队列重复供体锁定**：若同一患者同时出现在多个数据集（如 Rendeiro 2020 的 `GSE111014` scRNA 与 `GSE111013` ATAC，或 Dietrich/Huber 体系的 `mofaCLL`、`transcriptome_cll`、`PXD028936`），必须赋予相同的 `duplicate_donor_check_group`，审计脚本强制同一供体组只能落入唯一 `split_partition`。

---

## 2. 关键受控词表（Controlled Vocabularies）

### 2.1 `split_partition`（防泄漏切分区）
| 取值 | 含义 | 允许进入训练？ |
| :--- | :--- | :--- |
| `train` | 训练集（按 `cv_fold` 0–4 分折交叉验证） | 是 |
| `val` | 验证集（早停、超参选择、λ 权重调节） | 否（仅选模） |
| `test_internal` | 队列内留出患者的内部盲测集 | 严禁 |
| `test_loco` | **Leave-One-Context-Out（留一场景盲测集）**，例如整个 BTKi 临床用药队列或 JAKi 临床耐药队列 | 严禁 |
| `test_external_transfer` | 跨病种/临床预后零样本外部迁移集（DLBCL、CML、未治疗 CLL TTFT 队列） | 严禁 |
| `exclude` | 因 QC 不合格、诊断不明或严重混杂被剔除的样本（保留记录以供审稿追溯） | 严禁 |

### 2.2 `anchor_ordinal_level`（Phase 2 有序单调对比损失标签）
| 取值 | 生物学语义 | 典型场景 |
| :--- | :--- | :--- |
| `2_High_Active` | 通路确定高激活态 | CLL: LN 驻留、体外 anti-IgM 刺激；MPN: 同患者 `JAK2/CALR` mut 细胞、体外 rhEPO/IFN 刺激 |
| `1_Intermediate_Baseline` | 通路基线/静息态 | CLL: 未治疗 PB、未刺激对照；MPN: 同患者 `WT` 细胞、健康供体 CD34+ |
| `0_Low_Blocked` | 通路确定药物阻断态 | CLL: BTKi 稳定期（`treatment_days >= 120`）；MPN: JAKi 有效阻断态（非耐药进展期） |
| `NA_Unlabeled` | 不参与主通路单调监督（如 CLL `d30` 早期外排期、耐药复发期、或单细胞级标注样本） | 仅用于混杂分析、分支评估或由细胞级 `genotype_call` 派生 |

### 2.3 `branch_target_label`（亚通路分支解耦标签）
- **CLL / BCR**：`BCR_Total`, `BTK_NFkB_High`, `BTK_NFkB_Blocked`, `PI3K_Bypass`
- **MPN / JAK-STAT**：`STAT5_Axis`, `STAT1_Axis`, `JAK_STAT_Blocked`, `Bypass_DUSP6_MAPK`
- 未区分分支或无标签：`NA`

---

## 3. 必录关键混杂元数据（Phase 0 采集红线）

### CLL（BCR 通路）必录项
1. **`treatment_days` 与 `cll_btki_phase`**：必须精确区分 `d0_PreBTKi`（0 天）、`d30_EarlyEgress_Lymphocytosis`（用药后 1–8 周淋巴结外排导致的短暂淋巴细胞增多，**此时外周血混入了刚从 LN 排出的残留高表达细胞，严禁直接当成“纯阻断”标签**）与 `d120plus_SteadyBTKi`（≥90–120 天稳态阻断）。
2. **`cxcr4_cd5_egress_state` 与 `cxcr4_cd5_egress_index`**：记录 CXCR4/CD5 归巢-外排表型，防止模型把“组织迁移/外排基因”错当成“BCR 信号变化”。
3. **`ighv_status` 与 `del17p_tp53_status`**：Phase 4 预后分层检验（M-CLL vs U-CLL 内部细分高危组）必需协变量。
4. **`is_target_malignant_cell`**：PBMC 单细胞队列（如 `GSE111014`）中 Ibrutinib 治疗后 CLL 细胞占比会剧烈下降（T/Myeloid 占比上升），必须先隔离纯 `CLL_B_cell`。

### MPN（JAK-STAT 通路）必录项
1. **`ifn_alpha_history`**（`Never` / `Prior` / `Active` / `Unknown`）：**极易污染 STAT1 轴**，采集 MPN 队列（尤其 TARGET-seq / Bulk）时必须核查论文附表并显式标注！
2. **`mpn_driver_mutation` + `driver_vaf_pct` + `mpn_co_mutations`**：区分 *JAK2* V617F、*CALR* type 1/2、*MPL* W515 与三阴性，并记录表观/剪接体共突变（*ASXL1, TET2, DNMT3A, TP53, EZH2, SRSF2, U2AF1*）以剥离克隆演化混杂。
3. **`jaki_exposure_history`**：严格区分 JAKi 初治（`Naive`）、敏感在治（`Active`）与耐药/转 sAML（`Resistant_Relapsed`）。

### 通用单细胞混杂项（强制写入 `.h5ad.obs`）
- `global_patient_id`（患者批次）
- `total_counts` / `n_genes_by_counts`（测序深度 / UMI 稀疏度）
- `S_score` / `G2M_score` / `cell_cycle_phase`（细胞周期）
- `pct_counts_mt`（线粒体比例）

---

## 4. 使用流程
1. 从 `data/metadata/templates/` 复制 5 张模板至 `data/metadata/curated/`（去掉 `_template` 后缀）；
2. 每清洗完一个队列，追加至对应正式表，并在 `patient_metadata.tsv` 中锁定 `split_partition`；
3. 每次更新后**必须运行审计脚本**：
   ```powershell
   python scripts/04_validate_metadata_and_splits.py --mode curated
   ```
   仅当返回 `PASS (0 errors)` 时，才允许将该队列写入 `data/metadata/splits/` 并进入 Phase 1–4 建模。
