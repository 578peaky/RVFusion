"""
match depend on lane id
"""
import numpy as np
from collections import defaultdict
import cv2
from tqdm import tqdm

class PointMatch:

    def __init__(self):
        return

    def calculate_imgarea_threshold(self, image_data):
        """
        遍历图像点云数据，找到 y 值最大的点作为 threshold。
        
        参数:
            image_data: 图像点云数据，格式为 [[frame_id, carid, x, y, laneid], ...]
        
        返回:
            threshold: y 值的最大值
        """
        if not image_data:
            raise ValueError("图像点云数据为空")
        
        max_y = max(point[3] for point in image_data)  # 找到 y 值的最大值
        return max_y

    def calculate_radararea_threshold(self, radar_data):
        min_y = float('inf')
        for frame in radar_data:
            for point in frame['points']:
                y = point[1]
                if y < min_y:
                    min_y = y
        return min_y

    def match_point_clouds(self,image_data,radar_data, window=20, max_missing=5, match_thresh=10):
        """
        点匹配
        :param image_data: [[frame_id, carid, x, y, laneid], ...]。
        :param radar_data: [{'timestamp': timestamp, 'points': [[x, y, carid, laneid], ...]}, ...]。
        :param window: 车道稳定窗口
        :param max_missing: 最大缺失帧数
        :param match_thresh:确定匹配所需的连续帧数
        :return: 字典，键是图像车辆 ID，值是雷达车辆 ID。
        """
        self.img_area_threshold = self.calculate_imgarea_threshold(image_data)
        self.radar_area_threshold = self.calculate_radararea_threshold(radar_data)

        matched_results = defaultdict(lambda: {}) # 存储匹配结果
        matched_radarid = set()
        matched_imageid = set()
        match_counts = defaultdict(lambda: defaultdict(int))  # 按车道分组的匹配次数

        # 将图像数据按帧号分组
        image_frames = defaultdict(list)
        for entry in image_data:
            frame_id = entry[0]
            image_frames[frame_id-1].append(entry)
        
        # 遍历雷达帧在图像中找匹配
        for radar_frame in tqdm(radar_data, desc="Processing point match"):
            timestamp = radar_frame['timestamp']
            radar_points = radar_frame['points']
            
            # 假设帧号是雷达数据中的索引
            frame_id = radar_data.index(radar_frame)
            
            if frame_id not in image_frames:
                continue  # 如果没有对应的图像帧，跳过

            image_points = image_frames[frame_id]
            
            # 按车道ID分组
            radar_laneid_groups = defaultdict(list)
            for point in radar_points:
                laneid = point[3]
                radar_laneid_groups[laneid].append(point)
            
            image_laneid_groups = defaultdict(list)
            for point in image_points:
                laneid = point[-1]
                image_laneid_groups[laneid].append(point)
            
            # 按车道匹配
            for laneid in radar_laneid_groups.keys():
                if laneid not in image_laneid_groups:
                    continue  # 如果没有对应的图像车道数据，跳过

                radar_points_lane = radar_laneid_groups[laneid]
                image_points_lane = image_laneid_groups[laneid]
                
                # 由近及远排序各个车辆
                sorted_radar = self.sort_vehicle(radar_points_lane, 0)
                sorted_image = self.sort_vehicle(image_points_lane, 1)
                
                # # 处理异常情况 决定是否使用当前帧
                # if self.is_outofarea(sorted_image[0],sorted_radar[0]):
                #     continue
                #     # 回溯到最近的可靠帧
                #     nearest_radar, nearest_image = handle_mismatch(frame_id, matched_results[laneid])
                if self.check_vehicle_stability(sorted_radar[0][2], frame_id, laneid, radar_data, 'radar', window, max_missing) and self.check_vehicle_stability(sorted_image[0][1], frame_id, laneid, image_data, 'image', window, max_missing):
                    # 确定当前帧可作为首帧，通过时序传播匹配
                    self.propagate_matches(sorted_radar, sorted_image, matched_results, matched_radarid, matched_imageid, match_counts,laneid, frame_id, match_thresh)
        return matched_results

    def sort_vehicle(self, points, type):
        if type == 0:
            # 按照 y 值从小到大排序
            sorted_radar = sorted(points, key=lambda point: point[1])
            return sorted_radar
        else:
            # 按照 y 值从小到大排序
            sorted_image = sorted(points, key=lambda point: point[3], reverse=True)
            return sorted_image

    def is_outofarea(self, nearest_image, nearest_radar):
        # 筛选图像关键点距离
        if nearest_image[3] > self.img_area_threshold or nearest_radar[1] < self.radar_area_threshold:
            return True
        return False
    
    def check_vehicle_stability(self, carid, current_frame, laneid, all_data, datatype='radar', 
                            window=20, max_missing=5):
        """
        检查某车辆在当前帧前后窗口期内是否稳定在当前车道
        
        参数:
            carid (int): 要检查的车辆ID
            current_frame (int): 当前帧号（雷达数据用索引号，图像数据用第一列帧号）
            laneid (int): 当前车道ID
            all_data: 原始数据（雷达或图像格式）
            datatype (str): 数据类型，'radar' 或 'image'
            window (int): 时间窗口大小（帧数）采用时长一秒的帧数
            max_missing (int): 允许的最大缺失帧数 
        
        返回:
            tuple: 是否可作为首帧
        """
        # 预处理数据结构
        frame_map = defaultdict(dict)  # {frame: {carid: laneid}}
        
        if datatype == 'radar':
            # 处理雷达数据：按索引作为帧号
            for frame_idx, frame_data in enumerate(all_data):
                for point in frame_data['points']:
                    x, y, vid, lid, _ = point  # 解包雷达数据点
                    frame_map[frame_idx][vid] = lid
        elif datatype == 'image':
            # 处理图像数据：使用第一列作为帧号
            for entry in all_data:
                frame_num = entry[0]
                vid = entry[1]
                lid = entry[-1]  # 最后一列为laneid
                frame_map[frame_num-1][vid] = lid
        else:
            raise ValueError("无效数据类型，可选 'radar' 或 'image'")

        # 获取有效帧范围
        total_frames = max(frame_map.keys()) if datatype == 'image' else len(all_data)

        if current_frame <= window : return False
        if current_frame + window >= total_frames : return False
        start_frame = current_frame - window
        end_frame = current_frame + window
        
        # 统计匹配情况
        missing_count = 0
        
        for frame in range(start_frame, end_frame):
            # 跳过不存在的帧（图像数据可能有不连续帧号）
            if frame not in frame_map:
                continue

            vehicles = frame_map[frame]

            if carid in vehicles:
                if vehicles[carid] != laneid: return False
            else:
                missing_count += 1
                if missing_count > max_missing:
                    return False
        return True

    def propagate_matches(self, sorted_radar, sorted_image, matched_results, matched_radarid, matched_imageid,match_counts,laneid, frame_id, match_thresh=10):
        # 通过位置传播匹配
        i = 0
        while i < len(sorted_radar) and i < len(sorted_image):
            match_key = (sorted_radar[i][2], sorted_image[i][1])  # 使用车id作为匹配键
            if match_key[1] in matched_imageid or match_key[0] in matched_radarid: 
                i+=1
                continue   #如果已经匹配过的点 则忽略

            # 增加已匹配次数
            if match_key in match_counts[laneid]:
                match_counts[laneid][match_key] = (match_counts[laneid][match_key][0]+1,True)
            else:
                match_counts[laneid][match_key] = (1,True)

            # 如果连续10帧匹配成功，将此匹配加入可靠匹配字典
            if match_counts[laneid][match_key][0] >= match_thresh:
                matched_results[laneid][match_key[1]] = match_key[0]  #这里再同一个车道匹配中可能加入多个相同的匹配，到后面进行合并
                matched_imageid.add(match_key[1])
                matched_radarid.add(match_key[0])
                del match_counts[laneid][match_key]
            i+=1

        for match_key in list(match_counts[laneid].keys()):
            if not match_counts[laneid][match_key][1]: del match_counts[laneid][match_key]
            match_counts[laneid][match_key] = (match_counts[laneid][match_key][0],True)


# # Example usage:
# pm = PointMatch()
# radar_data = np.load('/disk1/lubohan/mydata/20250110_04_1/cloest_radar_point_withlaneid.npy', allow_pickle=True).tolist()
# image_data = np.load('/disk1/lubohan/mydata/20250110_04_1/video_20250110_132723_scene04_cloest_img_point_withlaneid.npy', allow_pickle=True).tolist()
# result = pm.match_point_clouds(image_data, radar_data)
# print(result)