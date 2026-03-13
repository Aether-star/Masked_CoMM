# 实验文件清单

## 1. PID探测实验（R, U_v, U_t, S）

### CoMM
- `/home/czz/code/multi/CoMM/probe_u_tac.py` - 材质分类（U_t）
- `/home/czz/code/multi/CoMM/probe_synergy.py.fixed` - 协同项（S）抓取成功预测
- 缺失：`probe_u_vis.py` - 颜色分类（U_v）
- 缺失：`probe_redundancy.py` - Form分类（R）

### Masked_CoMM
- 缺失：所有probe文件

### MViTac
- `/home/czz/code/multi/mvitac/probe_synergy.py` - 协同项（S）
- 缺失：其他probe文件

## 2. 视觉遮挡鲁棒性实验

### 多模态遮挡实验
- 缺失：`evaluate_visual_occlusion.py` (CoMM)
- 缺失：`evaluate_visual_occlusion.py` (Masked_CoMM)
- 缺失：`evaluate_visual_occlusion.py` (MViTac)
- 结果：`mvitac_multi_occlusion_results.json`
- 结果：`masked_comm_multi_occlusion_results.json`

### 抓取成功遮挡实验
- 缺失：`evaluate_visual_occlusion_grasping.py` (CoMM)
- 缺失：`evaluate_visual_occlusion_grasping.py` (Masked_CoMM)
- 缺失：`evaluate_visual_occlusion_grasping.py` (MViTac)
- 日志：`grasping_occlusion_results.log`

## 3. CKA相似度分析实验
- 缺失：`cka_analysis.py` 或 `cka_analysis_pairwise.py`
- 备份：`/home/czz/code/multi/cka_analysis_pairwise.py.import_fix_backup`
- 结果目录：`/home/czz/code/multi/cka_results/`

## 4. 分析文档
- 缺失：`grasping_occlusion_analysis.md`
- 缺失：`multi_occlusion_analysis_final.md`
- 缺失：`robustness_experiments_design.md`
- 缺失：`MVITAC_GRASPING_BUG_FIX.md`

