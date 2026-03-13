#!/bin/bash
# 修复重复的projection head保存

echo "🔧 修复重复的projection head..."

# 创建临时Python脚本来清理重复
cat > clean_duplicates.py << 'PYEOF'
import re

# 读取mvitac.py
with open('mvitac.py', 'r') as f:
    content = f.read()

# 查找并修复第一个save_checkpoint（best model）
pattern1 = r"(save_checkpoint\({\s*'epoch': epoch,\s*'arch': 'resnet18',\s*'state_dict_vis': model\.vision_base_q\.state_dict\(\),\s*'state_dict_tac': model\.tactile_base_q\.state_dict\(\),)\s*('state_dict_vis_head_intra':[^\}]+){2}(\s*'optimizer': optimizer\.state_dict\(\),)"

replacement1 = r"\1\n                'state_dict_vis_head_intra': model.vision_head_intra_q.state_dict(),\n                'state_dict_tac_head_intra': model.tactile_head_intra_q.state_dict(),\n                'state_dict_vis_head_inter': model.vision_head_inter_q.state_dict(),\n                'state_dict_tac_head_inter': model.tactile_head_inter_q.state_dict(),\3"

content = re.sub(pattern1, replacement1, content, flags=re.DOTALL)

# 手动清理：找到所有save_checkpoint并确保projection head只出现一次
lines = content.split('\n')
cleaned_lines = []
in_save_checkpoint = False
seen_projection_heads = False

for i, line in enumerate(lines):
    if 'save_checkpoint({' in line:
        in_save_checkpoint = True
        seen_projection_heads = False
        cleaned_lines.append(line)
    elif in_save_checkpoint and '}, filename=' in line:
        in_save_checkpoint = False
        seen_projection_heads = False
        cleaned_lines.append(line)
    elif in_save_checkpoint and 'state_dict_vis_head_intra' in line:
        if not seen_projection_heads:
            # 第一次遇到，保留接下来的4行projection head
            cleaned_lines.append(line)
            seen_projection_heads = True
        else:
            # 重复的，跳过这行和接下来的3行
            pass
    elif in_save_checkpoint and seen_projection_heads and any(x in line for x in ['state_dict_tac_head_intra', 'state_dict_vis_head_inter', 'state_dict_tac_head_inter']):
        # 检查是否是重复的projection head行
        if i > 0 and 'state_dict_vis_head_intra' in lines[i-1]:
            # 这是第一组的一部分，保留
            cleaned_lines.append(line)
        elif i > 3 and 'state_dict_tac_head_inter' in lines[i-3]:
            # 这是重复的第二组，跳过
            pass
        else:
            cleaned_lines.append(line)
    else:
        cleaned_lines.append(line)

with open('mvitac.py', 'w') as f:
    f.write('\n'.join(cleaned_lines))

print("✅ 清理完成")
PYEOF

python clean_duplicates.py
rm clean_duplicates.py

echo "✅ 修复完成"
