import os
import re

def analyze_calandra_classes():
    """
    分析Calandra数据集中的所有物体类别
    """
    dataset_path = "D:\\Human_Intent_Understanding_Dataset\\Calandra_data\\calandra_objects_split_object_wise"
    
    # 遍历train和test目录
    classes = set()
    for split in ['train', 'test']:
        kinect_dir = os.path.join(dataset_path, split, 'kinectA_rgb')
        if not os.path.exists(kinect_dir):
            continue
        
        # 获取所有kinect图像文件
        for filename in os.listdir(kinect_dir):
            if filename.endswith('.png'):
                # 使用正则表达式提取物体名称
                match = re.match(r'(.+?)_(success|failure)_', filename)
                if match:
                    object_name = match.group(1)
                    classes.add(object_name)
    
    # 打印所有类别
    print("Calandra数据集中的物体类别:")
    for cls in sorted(classes):
        print(f"- '{cls}'")
    
    print(f"\n总共有 {len(classes)} 个类别")

if __name__ == "__main__":
    analyze_calandra_classes()