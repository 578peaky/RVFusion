import pandas as pd
import numpy as np
from tqdm import tqdm
from RadarLaneID import RadarLaneID
import cv2
import os
from datetime import datetime, timedelta

class DataProcessor:
    def __init__(self, csv_path, video_path, Lane_flag=False, lane_width=3):
        """
        :param csv_path: 雷达数据路径
        :param video_path: 视频路径
        :param Lane_flag: 是否包含车道信息（如果是True，则num_lane参数失效）
        :param num_lane: 车道数
        """
        self.lane_width = lane_width
        self.csv_path = csv_path
        self.video_path = video_path
        self.radar_lane_boundary_path = os.path.join(os.path.dirname(csv_path), 'radar_lane_boundary.png')
        self.file_save_path_denoised = os.path.join(os.path.dirname(csv_path), 'denoised.npy')
        self.file_save_path_videoFrame = os.path.join(os.path.dirname(csv_path), 'frame_timestamps.npy')
        self.aligned_radardata_save_path = os.path.join(os.path.dirname(csv_path), 'cloest_radar_point_withlaneid.npy')
        self.Lane_flag = Lane_flag

    def Denoise(self, file_path, file_save_path_denoised):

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
        for i in tqdm(range(len(time_groups)), desc="Processing Denoise Operation"):
            # 当前时间组
            current_time = time_groups[i]

            # 获取当前时间组中 speed > 0 的 carId 集合
            current_carids = set(
                grouped.get_group(current_time).loc[grouped.get_group(current_time)['speed'] > 0, 'carId'])

            # 初始化标志变量
            in_next_10 = True  # 是否在后 10 个时间组的每个时间组中都存在

            # 检查往后 10 个时间组
            for j in range(1, 11):
                if i + j < len(time_groups):  # 确保索引合法
                    next_time = time_groups[i + j]
                    # 获取下一时间组中 speed > 0 的 carId 集合
                    next_carids = set(
                        grouped.get_group(next_time).loc[grouped.get_group(next_time)['speed'] > 0, 'carId'])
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
        result_denoised = [{'timestamp': entry['timestamp'], 'points': entry['points']} for entry in
                           filtered_grouped_points]

        # 保存结果
        np.save(file_save_path_denoised, np.asarray(result_denoised, dtype=object))

        return result_denoised

    def ExtractVideoFrame(self, video_path, file_save_path_videoFrame):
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

    def AlignCameraRadarTimestamp(self, frame_timestamps, radar_data, aligned_radar_save_path):

        # 用于存储所有的closest_radar
        closest_radars = []
        # 使用 tqdm 显示进度条
        with tqdm(total=len(frame_timestamps), desc="Processing Alignment using absolute timestamps") as pbar:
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

        return closest_radars

    def preprocess(self):
        # 调用Denoise方法
        result_denoised = self.Denoise(self.csv_path, self.file_save_path_denoised)

        # 调用ExtractVideoFrame方法
        video_frames = self.ExtractVideoFrame(self.video_path, self.file_save_path_videoFrame)

        # 调用AlignCameraRadarTimestamp方法
        aligned_radar_data = self.AlignCameraRadarTimestamp(video_frames, result_denoised, self.aligned_radardata_save_path)

        return aligned_radar_data
    
    def DenoiseV2(self, csv_path, Lane_flag):
        # 读取 CSV 文件
        df = pd.read_csv(csv_path)

        # 将 'time' 列转换为日期时间格式
        df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S.%f')

        # 按时间分组
        grouped = df.groupby('time')

        # 获取所有时间组（按升序排序）
        time_groups = sorted(grouped.groups.keys())

        # 创建一个新 DataFrame 保存最终结果
        filtered_df = pd.DataFrame()

        # 遍历每一时间组，仅检查往后 10 个时间组对比 carId
        for i in tqdm(range(len(time_groups)), desc="Processing radar data denoise"):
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
                current_filtered = grouped.get_group(current_time)[grouped.get_group(current_time)['carId'].isin(current_carids)]
                filtered_df = pd.concat([filtered_df, current_filtered])

        if Lane_flag:
            # 转换为嵌套的三维数组结构，每个 list 包含一个时间戳和对应的二维数组
            filtered_grouped_points = (
                filtered_df[filtered_df['speed'] > 0]
                .groupby('time')
                .apply(lambda g: {
                    'timestamp': g.name,
                    'points': g[['x', 'y', 'carId','laneId']].values.tolist()  # 包含 carId 信息
                })
            )
        else:
            # 转换为嵌套的三维数组结构，每个 list 包含一个时间戳和对应的二维数组
            filtered_grouped_points = (
                filtered_df[filtered_df['speed'] > 0]
                .groupby('time')
                .apply(lambda g: {
                    'timestamp': g.name,
                    'points': g[['x', 'y', 'carId',]].values.tolist()  # 包含 carId 信息
                })
            )

        # 转换为列表，每个元素是一个字典，包含时间戳和点数据
        radar_denoised_data = [{'timestamp': entry['timestamp'], 'points': entry['points']} for entry in filtered_grouped_points]
        return radar_denoised_data
    
    def ExtractVideoFrameV2(self, video_path, csv_path):
        # 读取 CSV 文件
        df = pd.read_csv(csv_path)
        # 将雷达点云的第一帧时间作为视频的起始时间
        created_time = pd.to_datetime(df['time'][0])

        # 打开视频文件
        cap = cv2.VideoCapture(video_path)

        # 检查视频文件是否成功打开
        if not cap.isOpened():
            print("无法打开视频文件")
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 获取视频总帧数
            frame_timestamps = []  # 用来保存每一帧的帧号和时间戳

            # 使用 tqdm 显示进度条
            for _ in tqdm(range(total_frames), desc="Processing video frames"):
                ret, frame = cap.read()  # 读取一帧
                if not ret:
                    break  # 如果没有更多帧，退出循环

                # 获取当前帧的时间戳（毫秒）
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)

                # 计算绝对时间戳（创建时间 + 当前帧时间戳）
                absolute_time = created_time + timedelta(milliseconds=timestamp)

                # 将时间戳转换为 datetime64[ns] 格式
                absolute_time = np.datetime64(absolute_time, 'ns')

                # 将帧号和时间戳保存到字典中
                # frame_timestamps.append({'frame_idx': frame_idx + 1, 'timestamp': absolute_time})

                frame_timestamps.append(absolute_time)

            

            return frame_timestamps
        
    def AlignCameraRadarTimestampV2(self, movie_timestamps, radar_denoised_data):
        # 初始化结果列表
        closest_radars = []

        # 如果雷达点云序列更长,我们会为每一帧视频找到最接近的点云帧,并将视频帧号添加到点云数据中.
        # 如果视频帧序列更长,我们会为每一帧点云找到最接近的视频帧,并将视频帧号添加到点云数据中.(待完善)
        # 判断哪个序列更长
        if len(radar_denoised_data) >= len(movie_timestamps):
            # 使用 tqdm 显示进度条
            with tqdm(total=len(movie_timestamps), desc="Processing timestamps") as pbar:

                # 如果雷达点云序列更长
                for video_frame_idx, video_timestamp in enumerate(movie_timestamps):

                    # 使用时间范围过滤雷达数据
                    filtered_radar_data = [
                        r for r in radar_denoised_data if r['timestamp'] <= video_timestamp
                    ]

                    # 如果 filtered_radar_data 不为空，找到与视频帧最接近的雷达帧
                    if filtered_radar_data:
                        closest_radar = min(
                            filtered_radar_data,
                            key=lambda r: abs(r['timestamp'] - video_timestamp)  # 找到时间差最小的雷达帧
                        )

                        # 将视频帧的索引添加到匹配的雷达帧中
                        closest_radar['frame_idx'] = video_frame_idx + 1  # 将 frame_idx 添加到雷达数据字典中

                        # 将最接近的雷达帧添加到结果列表中
                        closest_radars.append(closest_radar)

                    else:
                        closest_radars.append(None)  # 如果没有数据，则添加None

                    # 更新进度条
                    pbar.update(1)

                        # 这里可以处理最近的雷达帧，例如保存或者进一步处理
                    #     print(
                    #         f"Video frame {video_frame_idx + 1}: Closest radar frame found at timestamp {closest_radar['timestamp']}")
                    # else:
                    #     print(f"Video frame {video_frame_idx + 1}: No radar data found within 1 second range.")

        else:
            # (待完善)
            # 如果视频帧序列更长
            # 使用 range 和 len 来明确指定循环的总长度
            for radar_frame_idx, radar_timestamp in tqdm(enumerate(radar_denoised_data), total=len(radar_denoised_data),
                                                        desc="Processing radar frames (video frames longer)"):

                radar_timestamp = radar_timestamp['timestamp']

                # 使用时间范围过滤视频数据
                filtered_video_data = [
                    v for v in movie_timestamps if v['timestamp'] <= radar_timestamp
                ]

                # 如果 filtered_video_data 不为空，找到与点云帧最接近的视频帧
                if filtered_video_data:
                    closest_video = min(
                        filtered_video_data,
                        key=lambda v: abs(v['timestamp'] - radar_timestamp['timestamp'])  # 找到时间差最小的视频帧
                    )

                    # 将视频帧的索引添加到点云帧中
                    # 在雷达数据的当前点云中添加 'frame_idx' 键并存储对应的视频帧号
                    radar_denoised_data[radar_frame_idx]['frame_idx'] = closest_video['frame_idx']
        
        

        return closest_radars

    def preprocessV2(self):
        # 调用Denoise方法
        result_denoised = self.DenoiseV2(self.csv_path, self.Lane_flag)
        # 保存结果
        np.save(self.file_save_path_denoised, np.asarray(result_denoised, dtype=object))

        # 调用ExtractVideoFrame方法
        video_frames = self.ExtractVideoFrameV2(self.video_path, self.csv_path)
        # 直接保存帧号和时间戳
        np.save(self.file_save_path_videoFrame, video_frames)

        # 调用AlignCameraRadarTimestamp方法
        aligned_radar_data = self.AlignCameraRadarTimestampV2(video_frames, result_denoised)
        if not self.Lane_flag:
            radar_lane_id = RadarLaneID(png_path=self.radar_lane_boundary_path,lane_threshold=3)
            aligned_radar_data = radar_lane_id.add_lane_id(aligned_radar_data)

        np.save(self.aligned_radardata_save_path, aligned_radar_data)
        return aligned_radar_data

    def DenoiseV3(self, csv_path, Lane_flag):
        # 读取 CSV 文件
        df = pd.read_csv(csv_path)

        # 将 'time' 列转换为日期时间格式
        df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S.%f')

        # df = df[df['cartype'] == 1]
        # 仅保留 cartype 为 1 或 2 的数据
        # df = df[df['carType'].isin([1, 2])]

        # 按时间分组
        grouped = df.groupby('time')

        # 获取所有时间组（按升序排序）
        time_groups = sorted(grouped.groups.keys())

        # 创建一个新 DataFrame 保存最终结果
        filtered_df = pd.DataFrame()

        # 遍历每一时间组，仅检查往后 10 个时间组对比 carId
        for i in tqdm(range(len(time_groups)), desc="Processing radar data denoise"):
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
                current_filtered = grouped.get_group(current_time)[grouped.get_group(current_time)['carId'].isin(current_carids)]
                filtered_df = pd.concat([filtered_df, current_filtered])

        if Lane_flag:
            # 转换为嵌套的三维数组结构，每个 list 包含一个时间戳和对应的二维数组
            filtered_grouped_points = (
                filtered_df[(filtered_df['speed'] > 0) & (filtered_df['laneId'] != 0)]
                .groupby('time')
                .apply(lambda g: {
                    'timestamp': g.name,
                    'points': g[['x', 'y', 'carId', 'laneId', 'carType']].apply(lambda row: [row['x'], row['y'], row['carId'], row['laneId'], row['carType']], axis=1).tolist()  # laneId 减一
                })
            )
        else:
            # 转换为嵌套的三维数组结构，每个 list 包含一个时间戳和对应的二维数组
            filtered_grouped_points = (
                filtered_df[filtered_df['speed'] > 0]
                .groupby('time')
                .apply(lambda g: {
                    'timestamp': g.name,
                    'points': g[['x', 'y', 'carId','carType']].values.tolist()  # 包含 carId 信息
                })
            )

        # 过滤掉 y > 75 的点，存储在新的变量 filtered_grouped_points_yLessThan100
        filtered_grouped_points_yLessThan100 = filtered_grouped_points.apply(lambda g: {
            'timestamp': g['timestamp'],
            'points': [point for point in g['points'] if point[1] <= 75]  # point[1] 是 y 值
        })

        # 创建一个字典来存储 carId 相关的点
        carid_points_dict = {}

        # 遍历 filtered_grouped_points_yLessThan100，按 carId 组织数据
        for entry in tqdm(filtered_grouped_points_yLessThan100, desc="Grouping points by carId"):
            for point in entry['points']:
                x, y, carId, *rest = point  # 解包获取 carId 和可能的 laneId
                if len(rest) == 2:  # 如果有 laneId 和 carType
                    laneId, carType = rest
                else:  # 只有 carType
                    carType = rest[0]

                if carId not in carid_points_dict:
                    carid_points_dict[carId] = {'points': [], 'carTypes': []}

                carid_points_dict[carId]['points'].append(point)
                carid_points_dict[carId]['carTypes'].append(carType)

        # 统计每个 carId 最常见的 carType
        carid_to_dominant_carType = {}
        for carId, data in tqdm(carid_points_dict.items(), desc="Calculating dominant carType"):
            most_common_carType = max(set(data['carTypes']), key=data['carTypes'].count)
            carid_to_dominant_carType[carId] = most_common_carType

        # 更新 filtered_grouped_points 里的 carType
        for entry in tqdm(filtered_grouped_points, desc="Updating carType in filtered_grouped_points"):
            updated_points = []
            for point in entry['points']:
                x, y, carId, *rest = point
                if len(rest) == 2:  # 包含 laneId
                    laneId, _ = rest
                    updated_points.append([x, y, carId, laneId, carid_to_dominant_carType.get(carId, rest[-1])])
                else:  # 仅有 carType
                    updated_points.append([x, y, carId, carid_to_dominant_carType.get(carId, rest[-1])])

            entry['points'] = updated_points

        # 剔除 carType == 3 的点
        for entry in tqdm(filtered_grouped_points, desc="Removing points with carType 3"):
            entry['points'] = [point for point in entry['points'] if point[-1] == 1 or point[-1] == 2 or point[-1] == 3]  # 仅保留 carType 为 1 或 2 的点

        radar_denoised_data = [{'timestamp': entry['timestamp'], 'points': entry['points']} for entry in filtered_grouped_points]

        # 保存结果
        # np.save(denoised_radar_data_save_path, np.asarray(radar_denoised_data, dtype=object))

        return radar_denoised_data

    def ExtractVideoFrameV3(self, video_path, csv_path):
        # 读取 CSV 文件
        df = pd.read_csv(csv_path)
        # 将雷达点云的第一帧时间作为视频的起始时间
        created_time = pd.to_datetime(df['time'][0])

        # 打开视频文件
        cap = cv2.VideoCapture(video_path)

        # 检查视频文件是否成功打开
        if not cap.isOpened():
            print("无法打开视频文件")
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 获取视频总帧数
            frame_timestamps = []  # 用来保存每一帧的帧号和时间戳

            # 使用 tqdm 显示进度条
            for _ in tqdm(range(total_frames), desc="Processing video frames"):
                ret, frame = cap.read()  # 读取一帧
                if not ret:
                    break  # 如果没有更多帧，退出循环

                # 获取当前帧的时间戳（毫秒）
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)

                # 计算绝对时间戳（创建时间 + 当前帧时间戳）
                absolute_time = created_time + timedelta(milliseconds=timestamp)

                # 将时间戳转换为 datetime64[ns] 格式
                absolute_time = np.datetime64(absolute_time, 'ns')

                # 将帧号和时间戳保存到字典中
                # frame_timestamps.append({'frame_idx': frame_idx + 1, 'timestamp': absolute_time})

                frame_timestamps.append(absolute_time)

            # 直接保存帧号和时间戳
            # np.save(video_timestamp_save_path, frame_timestamps)

            return frame_timestamps

    def AlignCameraRadarTimestampV3(self, movie_timestamps, radar_denoised_data):
        print(len(movie_timestamps))

        # 初始化结果列表
        closest_radars = []

        # 如果雷达点云序列更长,我们会为每一帧视频找到最接近的点云帧,并将视频帧号添加到点云数据中.
        # 如果视频帧序列更长,我们会为每一帧点云找到最接近的视频帧,并将视频帧号添加到点云数据中.
        # 判断哪个序列更长
        if len(radar_denoised_data) >= len(movie_timestamps):
            # 使用 tqdm 显示进度条
            with tqdm(total=len(movie_timestamps), desc="Processing timestamps") as pbar:

                # 如果雷达点云序列更长
                for video_frame_idx, video_timestamp in enumerate(movie_timestamps):

                    # # 计算时间范围，前后各加1秒
                    # time_range_start = video_timestamp - np.timedelta64(1, 's')
                    # time_range_end = video_timestamp + np.timedelta64(1, 's')
                    #
                    # # 使用时间范围过滤雷达数据
                    # filtered_radar_data = [
                    #     r for r in radar_denoised_data if time_range_start <= r['timestamp'] <= time_range_end
                    # ]

                    # 使用时间范围过滤雷达数据
                    filtered_radar_data = [
                        r for r in radar_denoised_data if r['timestamp'] <= video_timestamp
                    ]

                    # 如果 filtered_radar_data 不为空，找到与视频帧最接近的雷达帧
                    if filtered_radar_data:
                        closest_radar = min(
                            filtered_radar_data,
                            key=lambda r: abs(r['timestamp'] - video_timestamp)  # 找到时间差最小的雷达帧
                        )

                        # 将视频帧的索引添加到匹配的雷达帧中
                        closest_radar['frame_idx'] = video_frame_idx + 1  # 将 frame_idx 添加到雷达数据字典中

                        # 将最接近的雷达帧添加到结果列表中
                        closest_radars.append(closest_radar)

                    else:
                        closest_radars.append(None)  # 如果没有数据，则添加None

                    # 更新进度条
                    pbar.update(1)

                    # 这里可以处理最近的雷达帧，例如保存或者进一步处理
                    #     print(
                    #         f"Video frame {video_frame_idx + 1}: Closest radar frame found at timestamp {closest_radar['timestamp']}")
                    # else:
                    #     print(f"Video frame {video_frame_idx + 1}: No radar data found within 1 second range.")
            return closest_radars
        else:
            # 如果视频帧序列更长
            # 使用 range 和 len 来明确指定循环的总长度
            for radar_frame_idx, radar_timestamp in tqdm(enumerate(radar_denoised_data), total=len(radar_denoised_data),
                                                         desc="Processing radar frames (video frames longer)"):

                radar_timestamp = radar_timestamp['timestamp']

                # 使用时间范围过滤视频数据
                filtered_video_data = [
                    v for v in movie_timestamps if v['timestamp'] <= radar_timestamp
                ]

                # 如果 filtered_video_data 不为空，找到与点云帧最接近的视频帧
                if filtered_video_data:
                    closest_video = min(
                        filtered_video_data,
                        key=lambda v: abs(v['timestamp'] - radar_timestamp['timestamp'])  # 找到时间差最小的视频帧
                    )

                    # 将视频帧的索引添加到点云帧中
                    # 在雷达数据的当前点云中添加 'frame_idx' 键并存储对应的视频帧号
                    radar_denoised_data[radar_frame_idx]['frame_idx'] = closest_video['frame_idx']
            return radar_denoised_data
        
    
    def resorted_radar_laneid(self, aligned_radar_data):
        # 构造哈希表，键为 laneId，值为对应的 x 值列表
        laneid_to_x_map = {}
        for entry in aligned_radar_data:
            for point in entry['points']:
                x, y, carId, laneId, carType = point
                laneid_to_x_map[laneId] = x
        # 根据排序后的键重新从 0 编号
        laneid_remap = {int(old_laneId): new_laneId for new_laneId, old_laneId in enumerate(sorted(laneid_to_x_map, key=lambda k: laneid_to_x_map[k]))}
        print(laneid_remap)
        ischeckset = set()
        for entry in aligned_radar_data:
            if entry['frame_idx'] in ischeckset: 
                continue
            ischeckset.add(entry['frame_idx'])
            for point in entry['points']:
                try:
                    point[3] = laneid_remap[int(point[3])]  # 更新 laneId
                except Exception as e:
                    print(f"Error updating laneId for point: {point}")
                    print(f"Exception: {e}")
                    raise
        return aligned_radar_data

    def preprocessV3(self):
        # 调用Denoise方法
        result_denoised = self.DenoiseV3(self.csv_path, self.Lane_flag)
        # 保存结果
        np.save(self.file_save_path_denoised, np.asarray(result_denoised, dtype=object))

        # 调用ExtractVideoFrame方法
        video_frames = self.ExtractVideoFrameV3(self.video_path, self.csv_path)
        # 直接保存帧号和时间戳
        np.save(self.file_save_path_videoFrame, video_frames)

        # 调用AlignCameraRadarTimestamp方法
        aligned_radar_data = self.AlignCameraRadarTimestampV3(video_frames, result_denoised)
        
        print(len(aligned_radar_data))
        
        if not self.Lane_flag:
            radar_lane_id = RadarLaneID(png_path=self.radar_lane_boundary_path,lane_threshold=self.lane_width)
            aligned_radar_data= radar_lane_id.add_lane_id(aligned_radar_data)
        # resorted_radar_laneid
        else: aligned_radar_data = self.resorted_radar_laneid(aligned_radar_data)    
        np.save(self.aligned_radardata_save_path, aligned_radar_data)
        return aligned_radar_data
    


# # 雷达点云预处理
# radar_processor = DataProcessor(
#   csv_path='/disk1/lubohan/mydata/20250311_174907/car_state()_20250311_174907.csv',
#   video_path='/disk1/lubohan/mydata/20250311_174907/video_20250311_174909.avi',
#   Lane_flag=True,
#   lane_width=3
# )
# # aligned_radar_data = radar_processor.preprocessV2
# aligned_radar_data = radar_processor.preprocessV3()
