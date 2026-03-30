import pandas as pd
import numpy as np
from tqdm import tqdm

import cv2
import os
from datetime import datetime, timedelta

# csv文件路径
csv_path = '/home/lubohan/RVFusion/server/data/mydata/20250110_01/car_state()_20250110_130104_scene02.csv'
# 视频文件路径
video_path = '/home/lubohan/RVFusion/server/data/mydata/20250110_01/video_20250110_130106_scene02.avi'


file_save_path_denoised = '/home/lubohan/RVFusion/server/AlignFrame/test/radarpoint_denoised.npy'
file_save_path_videoFrame = '/home/lubohan/RVFusion/server/AlignFrame/test/frame_timestamps.npy'
aligned_radardata_save_path = '/home/lubohan/RVFusion/server/AlignFrame/closest_radars.npy'

def Denoise(file_path, file_save_path_denoised):

    # 手动设置 created_time
    created_time = pd.to_datetime('2025-01-10 13:01:04.440643')

    # 读取 CSV 文件
    df = pd.read_csv(file_path)

    # 将 'time' 列转换为日期时间格式
    df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S.%f')

    # 计算时间差
    time_difference = created_time - df['time'][0]

    df['time'] = df['time'] + time_difference

    # 按时间分组
    grouped = df.groupby('time')

    # 获取所有时间组（按升序排序）
    time_groups = sorted(grouped.groups.keys())

    # 创建一个新 DataFrame 保存最终结果
    filtered_df = pd.DataFrame()

    # 遍历每一时间组，仅检查往后 10 个时间组对比 carId
    # 使用 tqdm 包装循环，显示进度条
    for i in tqdm(range(len(time_groups)), desc="Processing Time Groups"):
        # 当前时间组
        current_time = time_groups[i]

        # 获取当前时间组中 speed > 0 的 carId 集合
        current_carids = set(grouped.get_group(current_time).loc[grouped.get_group(current_time)['speed'] > 0, 'carId'])

        # 初始化标志变量
        in_next_10 = True  # 是否在后 10 个时间组的每个时间组中都存在

        # 检查往后 10 个时间组
        for j in range(1, 11):
            if i + j < len(time_groups):  # 确保索引合法
                next_time = time_groups[i + j]
                # 获取下一时间组中 speed > 0 的 carId 集合
                next_carids = set(grouped.get_group(next_time).loc[grouped.get_group(next_time)['speed'] > 0, 'carId'])
                current_carids &= next_carids  # 更新为交集
                if not current_carids:
                    in_next_10 = False  # 如果交集为空，则不满足条件
                    break
            else:
                in_next_10 = False
                break

        # 如果满足往后 10 个时间组的条件，则保留 carId
        if in_next_10:
            current_filtered = grouped.get_group(current_time)[
                grouped.get_group(current_time)['carId'].isin(current_carids)]
            filtered_df = pd.concat([filtered_df, current_filtered])

    # 转换为嵌套的三维数组结构，每个 list 包含一个时间戳和对应的二维数组
    filtered_grouped_points = (
        filtered_df[filtered_df['speed'] > 0]
        .groupby('time')
        .apply(lambda g: {
            'timestamp': g.name,
            'points': g[['x', 'y', 'carId']].values.tolist()  # 包含 carId 信息
        })
    )

    # 转换为列表，每个元素是一个字典，包含时间戳和点数据
    result_denoised = [{'timestamp': entry['timestamp'], 'points': entry['points']} for entry in filtered_grouped_points]

    # 保存结果
    np.save(file_save_path_denoised, np.asarray(result_denoised, dtype=object))

    return result_denoised


def ExtractVideoFrame(video_path, file_save_path_videoFrame):
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)

    # 手动设置视频的创建时间
    created_time = pd.to_datetime('2025-01-10 13:01:06.627243')

    # 检查视频文件是否成功打开
    if not cap.isOpened():
        print("无法打开视频文件")
    else:
        absolute_timestamps = []  # 用来保存每一帧的绝对时间戳
        while True:
            ret, frame = cap.read()  # 读取一帧
            if not ret:
                break  # 如果没有更多帧，退出循环

            # 获取当前帧的时间戳（毫秒）
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)

            # 计算绝对时间戳（创建时间 + 当前帧时间戳）
            absolute_time = created_time + timedelta(milliseconds=timestamp)

            # 将绝对时间戳添加到数组中
            absolute_timestamps.append(absolute_time)

        # 将结果保存为 NumPy 数组
        absolute_timestamps = np.array(absolute_timestamps, dtype='datetime64[ns]')
        np.save(file_save_path_videoFrame, absolute_timestamps)

        # 输出所有绝对时间戳
        # print("每一帧的绝对时间戳：")
        # print(absolute_timestamps)

        return absolute_timestamps

def AlignCameraRadarTimestamp(frame_timestamps, radar_data, aligned_radar_save_path):

    # 用于存储所有的closest_radar
    closest_radars = []
    # 使用 tqdm 显示进度条
    with tqdm(total=len(frame_timestamps), desc="Processing timestamps") as pbar:
        for frame_index, current_timestamp in enumerate(frame_timestamps):
            # 找到 2 秒前离得最近的点云数据
            target_timestamp = np.datetime64(current_timestamp) - np.timedelta64(2, 's')
            filtered_radar_data = [
                r for r in radar_data if r['timestamp'] <= target_timestamp
            ]

            if filtered_radar_data:
                closest_radar = min(
                    filtered_radar_data,
                    key=lambda r: abs(r['timestamp'] - target_timestamp)
                )

                # 将closest_radar添加到列表中
                closest_radars.append(closest_radar)
            else:
                closest_radars.append(None)  # 如果没有数据，则添加None

            # 更新进度条
            pbar.update(1)

    # 保存所有closest_radar数据到一个.npy文件
    # output_radar_path = '/home/lubohan/RVFusion/server/AlignFrame/closest_radars.npy'
    np.save(aligned_radar_save_path, closest_radars)

    print(f"处理完成，所有的 closest_radar 数据已保存到: {aligned_radar_save_path}")

    return  closest_radars



result_denoised = Denoise(csv_path, file_save_path_denoised)

video_frames = ExtractVideoFrame(video_path, file_save_path_videoFrame)

aligned_radar_data = AlignCameraRadarTimestamp(video_frames, result_denoised, aligned_radardata_save_path)