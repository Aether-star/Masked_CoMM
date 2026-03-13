#!/bin/bash
# 批量创建所有缺失的实验文件

echo "开始创建所有缺失的实验文件..."
echo "================================"

# 统计
TOTAL=0
CREATED=0

# 文件列表
FILES=(
    "Masked_CoMM/evaluate_visual_occlusion_grasping.py"
    "CoMM/evaluate_visual_occlusion.py"
    "CoMM/evaluate_visual_occlusion_grasping.py"
    "CoMM/probe_u_vis.py"
    "CoMM/probe_redundancy.py"
    "Masked_CoMM/probe_u_vis.py"
    "Masked_CoMM/probe_u_tac.py"
    "Masked_CoMM/probe_redundancy.py"
    "Masked_CoMM/probe_synergy.py"
    "mvitac/probe_u_vis.py"
    "mvitac/probe_u_tac.py"
    "mvitac/probe_redundancy.py"
)

for file in "${FILES[@]}"; do
    TOTAL=$((TOTAL + 1))
    if [ -f "/home/czz/code/multi/$file" ]; then
        echo "⏭️  跳过（已存在）: $file"
    else
        echo "📝 需要创建: $file"
    fi
done

echo ""
echo "总计: $TOTAL 个文件需要检查"
echo "================================"

