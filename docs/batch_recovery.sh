#!/bin/bash
# 批量恢复实验文件脚本

echo "开始批量恢复实验文件..."
echo "================================"

# 创建文件列表
cat > /tmp/recovery_list.txt << 'EOF'
Masked_CoMM/evaluate_visual_occlusion.py
Masked_CoMM/evaluate_visual_occlusion_grasping.py
CoMM/evaluate_visual_occlusion.py
CoMM/evaluate_visual_occlusion_grasping.py
CoMM/probe_u_vis.py
CoMM/probe_redundancy.py
Masked_CoMM/probe_u_vis.py
Masked_CoMM/probe_u_tac.py
Masked_CoMM/probe_redundancy.py
Masked_CoMM/probe_synergy.py
mvitac/probe_u_vis.py
mvitac/probe_u_tac.py
mvitac/probe_redundancy.py
docs/grasping_occlusion_analysis.md
docs/multi_occlusion_analysis_final.md
docs/robustness_experiments_design.md
docs/MVITAC_GRASPING_BUG_FIX.md
EOF

echo "需要恢复的文件列表："
cat /tmp/recovery_list.txt
echo ""
echo "总计: $(wc -l < /tmp/recovery_list.txt) 个文件"
echo "================================"

