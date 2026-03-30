import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import re
# 假设 DataProcessor 是一个已存在的、用于处理原始数据的类
# from DataProcessor import DataProcessor

# --- 全局变量 ---
# 用于记录处理过程中发生错误的文件夹路径
error_path = []

# --- 文件查找函数 ---

def find_csv_in_folder(folder_path):
    """在指定文件夹中查找唯一的 CSV 文件"""
    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    if len(csv_files) == 1:
        return os.path.join(folder_path, csv_files[0])
    elif len(csv_files) == 0:
        print(f"文件夹 {folder_path} 内未找到 CSV 文件。")
        return None
    else:
        print(f"文件夹 {folder_path} 内找到多个 CSV 文件，请检查。")
        return None

def find_video_file(folder_path):
    """在指定文件夹中查找符合命名规则的视频文件 (video_*.avi)"""
    pattern = re.compile(r'^video_.*\.avi$')
    video_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if pattern.match(f)
    ]
    
    if not video_files:
        print(f"在文件夹 {folder_path} 内未找到符合命名的视频文件。")
        return None  # 返回 None 而不是空列表，以便于检查
    
    return video_files[0]

# --- 核心处理函数 ---

def process_folder(folder_path):
    """处理单个文件夹，合并雷达 npy 文件和车辆属性 CSV 文件"""
    csv_path = find_csv_in_folder(folder_path)
    if not csv_path:
        return

    # 加载 CSV 数据
    csv_df = pd.read_csv(csv_path)
    
    # --- 功能补充：检查 CSV 是否包含所有必要列 ---
    required_columns = ['time', 'carId', 'speed', 'direction', 'length', 'width', 'height']
    if not all(col in csv_df.columns for col in required_columns):
        missing_cols = [col for col in required_columns if col not in csv_df.columns]
        print(f"CSV 文件 {csv_path} 缺少必要列: {missing_cols}")
        return
    
    # 将时间字符串转换为 datetime 对象，便于精确匹配
    csv_df['timestamp'] = pd.to_datetime(csv_df['time'])

    # 检查输入的 npy 文件是否存在
    npy_path = os.path.join(folder_path, 'cloest_radar_point_withlaneid.npy')
    if not os.path.exists(npy_path):
        print(f"未找到输入文件: {npy_path}")
        return

    # 加载雷达点云数据
    data = np.load(npy_path, allow_pickle=True)
    new_data = []

    for entry in data:
        timestamp = pd.to_datetime(entry['timestamp'])
        points = entry['points']

        # 筛选出当前时间戳对应的所有车辆行车数据
        frame_df = csv_df[csv_df['timestamp'] == timestamp]
        if frame_df.empty:
            # 如果当前时间戳在CSV中没有记录，可以跳过
            continue

        new_points = []
        for point in points:
            x, y, carid, laneid, cartype = point
            
            # 在当前帧的数据中，根据 carid 查找对应的车辆信息
            car_row = frame_df[frame_df['carId'] == carid]

            if not car_row.empty:
                # --- 功能补充：同时获取速度、方向、长、宽、高 ---
                row_data = car_row.iloc[0]
                speed = row_data['speed']
                direction = row_data['direction']
                length = row_data['length']
                width = row_data['width']
                height = row_data['height']
            else:
                # 如果在当前帧的CSV数据中找不到该carid，则所有值设为nan
                speed, direction, length, width, height = [np.nan] * 5

            # --- 功能补充：将新属性添加到数据点中 ---
            # 新的数据点格式: [x, y, speed, direction, length, width, height, cartype, laneid]
            new_points.append([x, y, speed, direction, length, width, height, cartype, laneid])

        # 尝试构建新的数据条目，并处理可能的异常
        try:
            new_entry = {
                'timestamp': timestamp,
                'points': new_points,
                'frame_idx': entry['frame_idx']
            }
            new_data.append(new_entry)
        except KeyError:
            # 如果原始数据中缺少 'frame_idx'，触发错误处理逻辑
            print(f"创建 new_entry 时出错: {folder_path} (可能缺少 'frame_idx' 键)")
            error_path.append(folder_path)
            
            # 以下为错误恢复逻辑示例，此处暂时注释，因为 DataProcessor 类未提供
            # video_path = find_video_file(folder_path)
            # if video_path and 'DataProcessor' in globals():
            #     radar_processor = DataProcessor(
            #         csv_path=csv_path,
            #         video_path=video_path,
            #         Lane_flag=False,
            #         lane_width=3
            #     )
            #     aligned_radar_data = radar_processor.preprocessV3()
            #     print("已尝试通过 DataProcessor 重新处理。")
            return

    # --- 功能补充：更新输出文件名以反映新的内容 ---
    save_path = os.path.join(folder_path, 'cloest_radar_point_with_attributes.npy')
    np.save(save_path, new_data)
    print(f"保存完成: {save_path}")

# --- 主执行函数 ---

def process_all_subfolders(root_folder):
    """遍历根目录下的所有子文件夹并执行处理"""
    # 收集所有包含目标文件的文件夹
    target_dirs = []
    for dirpath, _, filenames in os.walk(root_folder):
        if 'cloest_radar_point_withlaneid.npy' in filenames:
            target_dirs.append(dirpath)

    # 主处理流程
    for dirpath in tqdm(target_dirs, desc="主流程处理中"):
        print(f"\n正在处理文件夹: {dirpath}")
        process_folder(dirpath)
    
    print("\n--- 所有文件夹处理完毕 ---")
    
    # 如果有处理失败的文件夹，则进行重试
    if error_path:
        print(f"\n发现 {len(error_path)} 个错误文件夹，正在尝试重新处理...")
        for dirpath in tqdm(error_path, desc="错误重试中"):
            print(f"\n正在重试文件夹: {dirpath}")
            process_folder(dirpath)
        print("\n--- 错误重试处理完毕 ---")
    else:
        print("\n未发现处理错误的文件夹。")

# --- 使用示例 ---
# 调用主函数，开始处理
process_all_subfolders('/disk1/lubohan/mydata/')