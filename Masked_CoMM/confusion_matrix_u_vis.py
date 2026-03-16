#!/usr/bin/env python3
"""
为 Masked_CoMM 的 probe_u_vis.py 添加触觉分支混淆矩阵分析

目的：分析触觉分支在颜色分类任务上的错误模式
- 如果触觉分支在"颜色相似"的物体上出错（如分不清银色和灰色）
- 则证明它确实是靠关联物体身份在"猜"颜色，而非真正感知颜色
"""

import re


def add_confusion_matrix_import():
    """添加混淆矩阵导入"""
    return """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset.calandra import CalandraDataset
from pl_modules.comm import Masked_CoMM
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random"""


def add_plot_confusion_matrix_function():
    """添加绘制混淆矩阵的函数"""
    return '''

def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path=None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表
        title: 图表标题
        save_path: 保存路径（可选）
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 归一化到百分比
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # 创建图表
    plt.figure(figsize=(12, 10))
    
    # 使用seaborn绘制热图
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})
    
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('True Color', fontsize=12)
    plt.xlabel('Predicted Color', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 混淆矩阵已保存到: {save_path}")
    
    plt.close()
    
    return cm, cm_normalized


def analyze_tactile_confusion(y_true, y_pred, class_names):
    """
    分析触觉分支的混淆模式，判断是否在"猜"颜色
    
    重点关注：
    1. 颜色相似的类别之间的混淆（如银色vs灰色、白色vs银色）
    2. 高混淆率表明触觉无法真正感知颜色，而是通过物体身份关联
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    print(f"\\n{'='*80}")
    print("触觉分支混淆模式分析")
    print(f"{'='*80}")
    
    # 定义颜色相似对（容易混淆的颜色）
    similar_color_pairs = [
        ('silver', 'white'),
        ('silver', 'black'),
        ('white', 'brown'),
        ('blue', 'black'),
        ('red', 'brown'),
        ('yellow', 'orange'),
        ('green', 'blue'),
    ]
    
    # 创建颜色名称到索引的映射
    color_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    print("\\n🔍 颜色相似对混淆分析:")
    print("-" * 80)
    
    high_confusion_found = False
    for color1, color2 in similar_color_pairs:
        if color1 in color_to_idx and color2 in color_to_idx:
            idx1 = color_to_idx[color1]
            idx2 = color_to_idx[color2]
            
            # 计算双向混淆率
            confusion_1_to_2 = cm_normalized[idx1, idx2] if cm[idx1].sum() > 0 else 0
            confusion_2_to_1 = cm_normalized[idx2, idx1] if cm[idx2].sum() > 0 else 0
            
            if confusion_1_to_2 > 10 or confusion_2_to_1 > 10:  # 混淆率超过10%
                high_confusion_found = True
                print(f"⚠️  {color1:10s} ↔ {color2:10s}: "
                      f"{color1}→{color2}: {confusion_1_to_2:5.1f}%, "
                      f"{color2}→{color1}: {confusion_2_to_1:5.1f}%")
    
    if not high_confusion_found:
        print("✅ 未发现显著的颜色相似混淆（所有混淆率 < 10%）")
    
    # 找出最容易混淆的颜色对
    print("\\n🔝 Top-5 最容易混淆的颜色对:")
    print("-" * 80)
    
    confusion_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i].sum() > 0:
                confusion_rate = cm_normalized[i, j]
                if confusion_rate > 5:  # 只考虑混淆率>5%的
                    confusion_pairs.append((class_names[i], class_names[j], confusion_rate))
    
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    
    for rank, (true_color, pred_color, rate) in enumerate(confusion_pairs[:5], 1):
        print(f"{rank}. {true_color:10s} → {pred_color:10s}: {rate:5.1f}%")
    
    # 计算对角线准确率（正确分类率）
    print("\\n📊 各颜色分类准确率:")
    print("-" * 80)
    
    accuracies = []
    for i, color in enumerate(class_names):
        if cm[i].sum() > 0:
            acc = cm_normalized[i, i]
            accuracies.append((color, acc))
    
    accuracies.sort(key=lambda x: x[1])
    
    for color, acc in accuracies:
        status = "❌" if acc < 50 else "⚠️" if acc < 70 else "✅"
        print(f"{status} {color:10s}: {acc:5.1f}%")
    
    # 结论
    print(f"\\n{'='*80}")
    print("💡 结论:")
    print(f"{'='*80}")
    
    avg_acc = np.mean([acc for _, acc in accuracies])
    
    if high_confusion_found:
        print("⚠️  触觉分支在颜色相似的物体上存在显著混淆")
        print("   这表明触觉模态无法直接感知颜色信息")
        print("   而是通过学习到的物体身份关联来'猜测'颜色")
    
    if avg_acc < 50:
        print("⚠️  触觉分支整体准确率较低 (< 50%)")
        print("   证明触觉模态在颜色分类任务上能力有限")
    elif avg_acc < 70:
        print("⚠️  触觉分支准确率中等 (50-70%)")
        print("   可能通过物体身份关联获得了部分颜色信息")
    else:
        print("✅ 触觉分支准确率较高 (> 70%)")
        print("   可能通过强物体身份关联学习到了颜色模式")
    
    print(f"\\n平均准确率: {avg_acc:.1f}%")
'''


def modify_main_function(content):
    """修改main函数，添加混淆矩阵分析"""
    
    # 在最终评估结果后添加混淆矩阵分析
    pattern = r'(print\(f"实际: 视觉.*?\n)'
    
    addition = r'''\1
    # ========== 添加触觉分支混淆矩阵分析 ==========
    print(f"\\n{'='*80}")
    print("触觉分支混淆矩阵分析")
    print(f"{'='*80}")
    print("\\n目的: 分析触觉分支是否通过物体身份关联来'猜测'颜色")
    print("如果触觉在颜色相似的物体上出错，则证明它无法真正感知颜色\\n")
    
    # 获取实际出现的颜色
    actual_colors = sorted(set(results['tactile']['true_labels']))
    actual_color_names = [idx_to_color[i] for i in actual_colors]
    
    # 绘制触觉分支混淆矩阵
    cm_save_path = "tactile_confusion_matrix.png"
    plot_confusion_matrix(
        results['tactile']['true_labels'],
        results['tactile']['predictions'],
        actual_color_names,
        "Tactile Branch - Color Classification Confusion Matrix",
        save_path=cm_save_path
    )
    
    # 分析混淆模式
    analyze_tactile_confusion(
        results['tactile']['true_labels'],
        results['tactile']['predictions'],
        actual_color_names
    )
    
    # 对比：绘制视觉分支混淆矩阵作为参考
    print(f"\\n{'='*80}")
    print("视觉分支混淆矩阵（作为对比参考）")
    print(f"{'='*80}")
    
    cm_visual_save_path = "visual_confusion_matrix.png"
    plot_confusion_matrix(
        results['visual']['true_labels'],
        results['visual']['predictions'],
        actual_color_names,
        "Visual Branch - Color Classification Confusion Matrix",
        save_path=cm_visual_save_path
    )
'''
    
    content = re.sub(pattern, addition, content)
    
    return content


def main():
    """主函数"""
    print("="*80)
    print("为 Masked_CoMM probe_u_vis.py 添加触觉分支混淆矩阵分析")
    print("="*80)
    
    filepath = "/home/czz/code/multi/Masked_CoMM/probe_u_vis.py"
    # 读取文件
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份原文件
    backup_path = filepath + '.confusion_backup'
    with open(backup_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ 已备份原文件到: {backup_path}")
    
    # 1. 更新导入语句
    old_imports = """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset.calandra import CalandraDataset
from pl_modules.comm import Masked_CoMM
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter
import numpy as np
from sklearn.metrics import classification_report
import random"""
    
    new_imports = add_confusion_matrix_import()
    content = content.replace(old_imports, new_imports)
    print("✅ 已更新导入语句（添加 confusion_matrix, matplotlib, seaborn）")
    
    # 2. 在 set_seed 函数后添加混淆矩阵相关函数
    pattern = r'(def set_seed\(seed=42\):.*?print\(f"✅ 随机种子已设置为: \{seed\}"\)\n)'
    replacement = r'\1' + add_plot_confusion_matrix_function() + '\n'
    content = re.sub(pattern, replacement, content, flags=re.DOTALL)
    print("✅ 已添加混淆矩阵绘制和分析函数")
    
    # 3. 修改main函数，添加混淆矩阵分析
    content = modify_main_function(content)
    print("✅ 已在main函数中添加混淆矩阵分析代码")
    
    # 写入修改后的文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"\n{'='*80}")
    print("✅ 更新完成！")
    print(f"{'='*80}")
    print("\n📋 添加的功能:")
    print("  1. ✅ 导入 confusion_matrix, matplotlib, seaborn")
    print("  2. ✅ 添加 plot_confusion_matrix() 函数 - 绘制混淆矩阵热图")
    print("  3. ✅ 添加 analyze_tactile_confusion() 函数 - 分析触觉混淆模式")
    print("  4. ✅ 在main()中自动生成触觉和视觉分支的混淆矩阵")
    
    print("\n🎯 分析重点:")
    print("  - 颜色相似对的混淆率（如银色vs白色、蓝色vs黑色）")
    print("  - Top-5 最容易混淆的颜色对")
    print("  - 各颜色的分类准确率")
    print("  - 判断触觉是否通过物体身份关联来'猜测'颜色")
    
    print("\n📊 输出文件:")
    print("  - tactile_confusion_matrix.png - 触觉分支混淆矩阵")
    print("  - visual_confusion_matrix.png - 视觉分支混淆矩阵（对比参考）")
    
    print("\n🚀 运行更新后的代码:")
    print("  cd /home/czz/code/multi")
    print("  python Masked_CoMM/probe_u_vis.py")
    
    print("\n⚠️  恢复原版本:")
    print(f"  cp {backup_path} {filepath}")


if __name__ == "__main__":
    main()
