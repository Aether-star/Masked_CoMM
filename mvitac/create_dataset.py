"""
数据集创建脚本
该脚本用于从Calandra数据集的h5文件中提取图像数据，并按照对象和传感器类型组织保存
"""

import os
import deepdish as dd
import matplotlib.pyplot as plt
import time
import shutil

# ============================================================================
# 第一部分：加载h5文件列表
# ============================================================================

# 输入文件夹路径
folderIn = 'calandradaraset/'
# 文件扩展名
extension_in = 'h5'

# 获取所有h5文件的文件名
namefiles = [each for each in os.listdir(folderIn) if each.endswith(extension_in)]
namefiles.sort()
print('Name files: %s' % namefiles)
print('Number files: %d' % len(namefiles))

# 指定要加载的文件索引列表（0-37，共38个文件）
idxs = [i for i in range(38)]

# 根据索引生成文件名列表
namefiles = ['calandra_corl2017_%03d.h5' % idx for idx in idxs]
print('Name files: %s' % namefiles)

# ============================================================================
# 第二部分：从h5文件中提取图像并保存
# 该脚本执行时间较长，每个h5文件大约需要5分钟（在i9-13900K CPU上）
# 处理全部38个文件大约需要3小时
# ============================================================================

# 输出文件夹路径
folderOut = 'calandra_objects/'
if not os.path.exists(folderOut):
    os.makedirs(folderOut)

# 记录开始时间
start_time = time.time()

# 遍历所有h5文件
for namefile in namefiles:
    # 从文件中加载数据
    print('Loading file: %s' % namefile)
    t = dd.io.load(folderIn+namefile)
    n_data = len(t)
    print("N data: %d" % n_data)
    
    # 遍历文件中的每个样本
    for i in range(n_data):
        # 获取对象名称和抓取状态
        object_name = t[i]['object_name']
        is_gripping = t[i]['is_gripping']
        # 将对象名称转换为字符串
        object_name = object_name.decode('utf-8')
        
        # 为对象创建目录（如果不存在）
        if not os.path.exists(folderOut+object_name):
            os.makedirs(folderOut+object_name)
            
        # 为不同传感器创建子目录（如果不存在）
        if not os.path.exists(folderOut+object_name+'/kinectA_rgb'):
            os.makedirs(folderOut+object_name+'/kinectA_rgb')
        if not os.path.exists(folderOut+object_name+'/gelsightA'):
            os.makedirs(folderOut+object_name+'/gelsightA')
        if not os.path.exists(folderOut+object_name+'/gelsightB'):
            os.makedirs(folderOut+object_name+'/gelsightB')
            
        # 查找当前对象已有样本的最大索引
        idx = 0
        while os.path.exists(folderOut+object_name+'/'+'kinectA_rgb/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'kinectA_rgb_before'+'_'+str(idx)+'.png'):
            idx += 1
        
        # 保存图像到相应目录
        # kinectA_rgb传感器的三个阶段图像（before, during, after）
        plt.imsave(folderOut+object_name+'/'+'kinectA_rgb/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'kinectA_rgb_before'+'_'+str(idx)+'.png', t[i]['kinectA_rgb_before'])
        plt.imsave(folderOut+object_name+'/'+'kinectA_rgb/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'kinectA_rgb_during'+'_'+str(idx)+'.png', t[i]['kinectA_rgb_during'])
        plt.imsave(folderOut+object_name+'/'+'kinectA_rgb/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'kinectA_rgb_after'+'_'+str(idx)+'.png', t[i]['kinectA_rgb_after'])
        
        # gelsightA传感器的三个阶段图像
        plt.imsave(folderOut+object_name+'/'+'gelsightA/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightA_before'+'_'+str(idx)+'.png', t[i]['gelsightA_before'])
        plt.imsave(folderOut+object_name+'/'+'gelsightA/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightA_during'+'_'+str(idx)+'.png', t[i]['gelsightA_during'])
        plt.imsave(folderOut+object_name+'/'+'gelsightA/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightA_after'+'_'+str(idx)+'.png', t[i]['gelsightA_after'])
        
        # gelsightB传感器的三个阶段图像
        plt.imsave(folderOut+object_name+'/'+'gelsightB/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightB_before'+'_'+str(idx)+'.png', t[i]['gelsightB_before'])
        plt.imsave(folderOut+object_name+'/'+'gelsightB/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightB_during'+'_'+str(idx)+'.png', t[i]['gelsightB_during'])
        plt.imsave(folderOut+object_name+'/'+'gelsightB/'+object_name+'_'+('success' if is_gripping else 'failure')+'_'+'gelsightB_after'+'_'+str(idx)+'.png', t[i]['gelsightB_after'])
        
        # 每处理50个样本打印一次进度
        if i % 50 == 0:
            print("Progress: %d/%d" % (i, n_data))
            print("Time elapsed: %d seconds" % (time.time() - start_time))
            
print("Done!")
print("Time elapsed: %d seconds" % (time.time() - start_time))

# ============================================================================
# 第三部分：移除只有成功或只有失败样本的对象
# ============================================================================

# 检查每个对象是否同时包含成功和失败样本，如果只有一种则删除该对象文件夹
folderOut = 'calandra_objects/'
objects = [each for each in os.listdir(folderOut) if os.path.isdir(folderOut+each)]

for obj in objects:
    # 查找成功和失败的样本
    success = [each for each in os.listdir(folderOut+obj) if each.endswith('success')]
    failure = [each for each in os.listdir(folderOut+obj) if each.endswith('failure')]
    
    # 如果只有成功样本或只有失败样本，则删除该对象
    if len(success) == 0 or len(failure) == 0:
        shutil.rmtree(folderOut+obj)
        print("Removed object: %s" % obj)

# ============================================================================
# 第四部分：按对象划分训练集和测试集
# ============================================================================

# 输入和输出文件夹路径
folderIn = 'calandra_objects/'
folderOut = 'calandra_objects_split_object_wise/'

# 训练集对象列表（32个对象）
train_objects = ['cinnamon', 'potato', 'aspirin', 'red_turtle', 'happy_fall_stone', 
                 'monster_truck', 'soft_red_cube', 'lime', 'ogx_shampoo', 'peanut_butter', 
                 'chocolate_shake', 'webcam_box', 'rubics_cube', 'muffin', 'red_bull', 
                 'purple_small_plastic_fruit', 'onion', 'soft_blue_hexagon', 'plastic_cow', 
                 'fox_head', 'small_coffe_cup', 'lemon', 'red_apple', '3d_printed_white_ball', 
                 'set_small_plastic_men_police_man', 'dog_toy_ice_cream_cone', 'playdoh_container', 
                 'bandaid_box', 'emergency_stop_button_for_sawyer', 'plastic_duck', 
                 'brown_paper_cup_2_upside', 'mentos_gum_can']

# 测试集对象列表（8个对象）
test_objects = ['international_travel_adapter', '3d_printed_blue_connector', 'soft_zebra', 
                'fake_flower_in_pot', 'metal_can', 'french_dip', 'metal_cylinder_with_holes', 
                'soft_beer_bottle_holder']

# 创建输出目录结构
if not os.path.exists(folderOut):
    os.makedirs(folderOut)
if not os.path.exists(folderOut+'train'):
    os.makedirs(folderOut+'train')
if not os.path.exists(folderOut+'test'):
    os.makedirs(folderOut+'test')

# 为训练集创建传感器子目录
if not os.path.exists(folderOut+'train'+'/kinectA_rgb'):
    os.makedirs(folderOut+'train'+'/kinectA_rgb')
if not os.path.exists(folderOut+'train'+'/gelsightA'):
    os.makedirs(folderOut+'train'+'/gelsightA')
if not os.path.exists(folderOut+'train'+'/gelsightB'):
    os.makedirs(folderOut+'train'+'/gelsightB')

# 为测试集创建传感器子目录
if not os.path.exists(folderOut+'test'+'/kinectA_rgb'):
    os.makedirs(folderOut+'test'+'/kinectA_rgb')
if not os.path.exists(folderOut+'test'+'/gelsightA'):
    os.makedirs(folderOut+'test'+'/gelsightA')
if not os.path.exists(folderOut+'test'+'/gelsightB'):
    os.makedirs(folderOut+'test'+'/gelsightB')
    
# 复制训练集对象的样本到训练文件夹
for obj in train_objects:
    for sensor in ['kinectA_rgb', 'gelsightA', 'gelsightB']:
        # 复制该对象的所有样本
        for each in os.listdir(folderIn+obj+'/'+sensor):
            shutil.copy(folderIn+obj+'/'+sensor+'/'+each, folderOut+'train/'+sensor+'/'+each)
            
# 复制测试集对象的样本到测试文件夹
for obj in test_objects:
    for sensor in ['kinectA_rgb', 'gelsightA', 'gelsightB']:
        # 复制该对象的所有样本
        for each in os.listdir(folderIn+obj+'/'+sensor):
            shutil.copy(folderIn+obj+'/'+sensor+'/'+each, folderOut+'test/'+sensor+'/'+each)

print("数据集划分完成！")
