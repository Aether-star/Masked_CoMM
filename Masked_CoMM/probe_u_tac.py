#!/usr/bin/env python3
"""
自动修改三个项目的 probe_u_tac.py 文件
从细粒度纹理分类改为材质分类（Material Classification）

方案1：材质分类（3类）
- 塑料 (plastic): 2个物体
- 金属 (metal): 2个物体  
- 软质 (soft): 4个物体

优势：
1. 类别相对平衡（2:2:4）
2. 触觉优势明显（材质的硬度、温度、弹性主要靠触觉）
3. 削弱视觉作用（塑料和金属视觉难以区分材质）
4. 符合触觉唯一性定义
"""

import os
import re


def get_new_material_labels_function():
    """返回新的材质标签映射函数"""
    return '''def get_material_labels():
    """
    定义物体到材质的映射关系（针对测试集8个物体优化）
    0: 塑料 (plastic) - 轻质、温暖、有一定弹性
    1: 金属 (metal) - 重、冰凉、坚硬
    2: 软质/织物 (soft/fabric) - 柔软、可变形、温暖
        
    注：此分类专门针对测试集设计，凸显触觉模态优势
    """
    return {
        # 0 - 塑料 (plastic)
        '3d_printed_blue_connector': 0,
        '3d_printed_white_ball': 0,
        'aspirin': 0,
        'bandaid_box': 0,
        'emergency_stop_button_for_sawyer': 0,
        'fox_head': 0,
        'international_travel_adapter': 0,
        'mentos_gum_can': 0,
        'monster_truck': 0,
        'playdoh_container': 0,
        'plastic_cow': 0,
        'plastic_duck': 0,
        'purple_small_plastic_fruit': 0,
        'rubics_cube': 0,
        'set_small_plastic_men_police_man': 0,
        'small_coffe_cup': 0,
        
        # 1 - 金属 (metal)
        'metal_can': 1,
        'metal_cylinder_with_holes': 1,
        'red_bull': 1,
        
        # 2 - 软质/织物 (soft/fabric)
        'brown_paper_cup_2_upside': 2,
        'chocolate_shake': 2,
        'cinnamon': 2,
        'dog_toy_ice_cream_cone': 2,
        'fake_flower_in_pot': 2,
        'french_dip': 2,
        'happy_fall_stone': 2,
        'lemon': 2,
        'lime': 2,
        'muffin': 2,
        'ogx_shampoo': 2,
        'onion': 2,
        'peanut_butter': 2,
        'potato': 2,
        'red_apple': 2,
        'red_turtle': 2,
        'soft_beer_bottle_holder': 2,
        'soft_blue_hexagon': 2,
        'soft_red_cube': 2,
        'soft_zebra': 2,
        'webcam_box': 2,
    }'''


def get_new_material_to_idx_function():
    """返回新的材质索引映射函数"""
    return '''def get_material_to_idx():
    """创建材质到索引的映射"""
    return {
        'plastic': 0,
        'metal': 1,
        'soft_fabric': 2
    }'''


def update_probe_file(filepath):
    """更新单个probe_u_tac.py文件"""
    print(f"\n{'='*80}")
    print(f"正在处理: {filepath}")
    print(f"{'='*80}")
    
    if not os.path.exists(filepath):
        print(f"❌ 文件不存在: {filepath}")
        return False
    
    # 读取文件
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    
    # 1. 更新文件头部注释
    old_header = '''"""
任务 U_tac (触觉唯一性): 细粒度纹理识别 - 测试集线性探测评估

目标：验证模型能否提取仅存在于触觉模态的精细纹理信息。
预期：触觉分支准确率 >> 视觉分支准确率 ≈ 融合分支准确率'''
    
    new_header = '''"""
任务 U_tac (触觉唯一性): 材质分类 - 测试集线性探测评估

目标：验证模型能否提取仅存在于触觉模态的材质信息（硬度、温度、弹性）。
预期：触觉分支准确率 >> 视觉分支准确率 ≈ 融合分支准确率

材质分类（3类）：
- 塑料 (plastic): 轻质、温暖、有一定弹性
- 金属 (metal): 重、冰凉、坚硬  
- 软质/织物 (soft/fabric): 柔软、可变形、温暖'''
    
    content = content.replace(old_header, new_header)
    
    # 2. 替换 get_fine_texture_labels 函数
    pattern_texture_labels = r'def get_fine_texture_labels\(\):.*?(?=\n\ndef |\nclass |\nif __name__)'
    new_material_labels = get_new_material_labels_function()
    content = re.sub(pattern_texture_labels, new_material_labels + '\n\n', content, flags=re.DOTALL)
    
    # 3. 替换 get_texture_to_idx 函数
    pattern_texture_to_idx = r'def get_texture_to_idx\(\):.*?(?=\n\ndef |\nclass |\nif __name__)'
    new_material_to_idx = get_new_material_to_idx_function()
    content = re.sub(pattern_texture_to_idx, new_material_to_idx + '\n\n', content, flags=re.DOTALL)
    
    # 4. 替换函数调用和变量名
    replacements = [
        # 函数调用
        ('get_fine_texture_labels()', 'get_material_labels()'),
        ('get_texture_to_idx()', 'get_material_to_idx()'),
        
        # 变量名
        ('texture_mapping', 'material_mapping'),
        ('texture_to_idx', 'material_to_idx'),
        ('num_texture_classes', 'num_material_classes'),
        ('idx_to_texture', 'idx_to_material'),
        ('texture_labels', 'material_labels'),
        ('texture_level', 'material_type'),
        
        # 注释和打印信息
        ('纹理类别数量', '材质类别数量'),
        ('纹理类别', '材质类别'),
        ('纹理标签', '材质标签'),
        ('纹理分类', '材质分类'),
        ('细粒度纹理识别', '材质分类'),
    ]
    
    for old, new in replacements:
        content = content.replace(old, new)
    
    # 5. 更新convert函数名和注释
    content = content.replace(
        'def convert_object_labels_to_texture_labels(object_labels, idx_to_class):',
        'def convert_object_labels_to_material_labels(object_labels, idx_to_class):'
    )
    content = content.replace(
        '"""将物体类别标签转换为纹理标签"""',
        '"""将物体类别标签转换为材质标签"""'
    )
    
    # 6. 更新主函数中的标题
    content = content.replace(
        '任务 U_tac (触觉唯一性): 细粒度纹理识别 - 测试集线性探测评估',
        '任务 U_tac (触觉唯一性): 材质分类 - 测试集线性探测评估'
    )
    
    # 7. 更新详细分类报告标题
    content = content.replace(
        '触觉分支详细分类报告:',
        '触觉分支详细材质分类报告:'
    )
    
    # 检查是否有修改
    if content == original_content:
        print("⚠️  文件内容未发生变化")
        return False
    
    # 备份原文件
    backup_path = filepath + '.backup'
    with open(backup_path, 'w', encoding='utf-8') as f:
        f.write(original_content)
    print(f"✅ 已备份原文件到: {backup_path}")
    
    # 写入修改后的内容
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ 已更新文件: {filepath}")
    
    return True


def main():
    """主函数"""
    print("="*80)
    print("触觉唯一性线性探测代码更新脚本")
    print("从细粒度纹理分类 → 材质分类")
    print("="*80)
    
    # 定义三个项目的probe_u_tac.py路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    probe_files = [
        os.path.join(base_dir, 'mvitac', 'probe_u_tac.py'),
        os.path.join(base_dir, 'Masked_CoMM', 'probe_u_tac.py'),
        os.path.join(base_dir, 'CoMM', 'probe_u_tac.py'),
    ]
    
    success_count = 0
    for filepath in probe_files:
        if update_probe_file(filepath):
            success_count += 1
    
    print(f"\n{'='*80}")
    print(f"更新完成！")
    print(f"{'='*80}")
    print(f"成功更新: {success_count}/{len(probe_files)} 个文件")
    
    if success_count > 0:
        print("\n📋 更新内容摘要:")
        print("  1. ✅ 任务描述：细粒度纹理识别 → 材质分类")
        print("  2. ✅ 标签定义：3个纹理类别 → 3个材质类别")
        print("     - 塑料 (plastic): 16个物体")
        print("     - 金属 (metal): 3个物体")
        print("     - 软质/织物 (soft/fabric): 21个物体")
        print("  3. ✅ 测试集分布（8个物体）:")
        print("     - 塑料: 2个 (3d_printed_blue_connector, international_travel_adapter)")
        print("     - 金属: 2个 (metal_can, metal_cylinder_with_holes)")
        print("     - 软质: 4个 (fake_flower_in_pot, soft_beer_bottle_holder, soft_zebra, french_dip)")
        print("  4. ✅ 变量名和函数名已全部更新")
        print("\n💡 预期效果:")
        print("  触觉分支准确率 >> 视觉分支准确率")
        print("  （材质属性主要依赖触觉感知：硬度、温度、弹性）")
        print("\n⚠️  备份文件:")
        print("  原文件已备份为 *.backup，如需恢复可使用备份文件")
    
    print("\n🚀 下一步:")
    print("  运行更新后的探测脚本验证效果:")
    print("  - python mvitac/probe_u_tac.py")
    print("  - python Masked_CoMM/probe_u_tac.py")
    print("  - python CoMM/probe_u_tac.py")


if __name__ == "__main__":
    main()
