"""
radar_point_with_laneid
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from collections import defaultdict
from sklearn.svm import SVC
from tqdm import tqdm


class RadarLaneID:
    def __init__(self, png_path, lane_threshold=2.0):
        self.png_path = png_path
        self.lane_threshold = lane_threshold
        return

    def extract_trajectories(self, radar_data):
        """
        提取每辆车的轨迹
        :param radar_data: 雷达点云数据，格式为 [{'timestamp': timestamp, 'points': [[x, y, carid], ...]}, ...]
        :return: 轨迹字典，键是车辆ID，值是轨迹点列表
        """
        trajectories = defaultdict(list)
        for frame in radar_data:
            for point in frame['points']:
                x, y, carid, _= point
                trajectories[carid].append((x, y))
        return trajectories

    def filter_lane_changes(self, trajectories):
        """
        过滤掉变道的轨迹
        :param trajectories: 轨迹字典，键是车辆ID，值是轨迹点列表
        :return: 过滤后的轨迹字典
        """
        lane_shifts = []
        for carid, points in trajectories.items():
            if len(points) > 1:
                start_x = points[0][0]
                end_x = points[-1][0]
                lane_shifts.append(abs(end_x - start_x))
        if lane_shifts:
            average_lane_shift = np.mean(lane_shifts)
        else:
            average_lane_shift = 0

            
        # print(average_lane_shift)
        # self.lane_threshold = average_lane_shift
        filtered_trajectories = {}
        for carid, points in trajectories.items():
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            if max(x_coords) - min(x_coords) <= 2 + average_lane_shift and abs(y_coords[-1] - y_coords[0]) >= 150:
                filtered_trajectories[carid] = points
        return filtered_trajectories
    
    def draw_lane_boundaries(self, lane_boundaries, lane_collection):
            # 可视化 lane_collection
            plt.figure(figsize=(10, 8))
            colors = ['red', 'green', 'blue']
            # for i, lane in lane_collection:
            for i, lane in enumerate(lane_collection):
                for points in lane['points']:
                    x_coords = [p[0] for p in points]
                    y_coords = [p[1] for p in points]
                    plt.scatter(x_coords, y_coords, color=colors[i % len(colors)], s=10, label=f'Lane {i}' if points == lane['points'][0] else "")

            for (slope, intercept) in lane_boundaries:
                x_vals = np.array(plt.xlim())
                y_vals = intercept + slope * x_vals
                plt.plot(x_vals, y_vals, 'k-', label='Supporting Hyperplane')
            plt.ylim(0, 300)
            plt.xlim(-10, 10)
            plt.xlabel('X')
            plt.ylabel('Y')
            plt.title('Lane Collection Visualization')
            plt.legend()
            plt.savefig(self.png_path)

    def add_lane_id(self, radar_data):
        """
        给雷达点云的每个点添加车道线ID
        :param radar_data: 雷达点云数据，格式为 [{'timestamp': timestamp, 'points': [[x, y, carid], ...], 'frame_idx':idx}, ...]
        :return: 添加车道线ID后的雷达点云数据
        """
        # print('Adding lane id...')
        filtered_trajectories = self.filter_lane_changes(self.extract_trajectories(radar_data))

        # 计算每条轨迹的x值均值
        avg_x_positions = {carid: np.mean([p[0] for p in points]) for carid, points in filtered_trajectories.items()}
        #TODO: 先对avg_x_positions进行排序
        avg_x_positions = dict(sorted(avg_x_positions.items(), key=lambda item: item[1]))

        def group_lanes(trajectories, avg_x_positions):
            lane_collection = []
            for carid, avg_x in avg_x_positions.items():
                added_to_existing_lane = False
                for lane in lane_collection:
                    if abs(avg_x - lane['aver_x']) <= self.lane_threshold:
                        lane['points'].append(trajectories[carid])
                        # lane['aver_x'] = np.mean([p[0] for traj in lane['points'] for p in traj])
                        added_to_existing_lane = True
                        break
                if not added_to_existing_lane:
                    new_lane = {'aver_x': avg_x, 'points': [trajectories[carid]]}
                    lane_collection.append(new_lane)
                lane_collection.sort(key=lambda lane: lane['aver_x'])
            return lane_collection


        def create_lane_boundary1(lane_collection):
            """
            通过SVM计算车道分界线
            """
            # 对lane_collection中每条车道的所有车辆轨迹作为聚类后的结果，先通过合适方法求出不同类别的分割直线
            lane_boundaries = []
            for lane_id in tqdm(range(len(lane_collection)-1), desc="SVM calculating boundaries..."):
                X = np.vstack((np.array([p for traj in lane_collection[lane_id]['points'] for p in traj]), 
                            np.array([p for traj in lane_collection[lane_id+1]['points'] for p in traj])))
                y = np.hstack((np.zeros(len([p for traj in lane_collection[lane_id]['points'] for p in traj])), 
                            np.ones(len([p for traj in lane_collection[lane_id+1]['points'] for p in traj]))))
                svm = SVC(kernel='linear')
                svm.fit(X, y)
                # 获取超平面的参数
                w = svm.coef_[0]
                b = svm.intercept_[0]

                # 计算超平面的斜率和截距
                slope = -w[0] / w[1]
                intercept = -b / w[1]

                # 将车道线函数加入到lane_boundaries中
                lane_boundaries.append((slope, intercept))

            return lane_boundaries

        
        def find_lane_id(x, y, lane_boundaries):
            """
            根据点 (x, y) 的坐标找到对应的车道ID
            """
            for i, (slope, intercept) in enumerate(lane_boundaries):
                boundary_x = (y - intercept) / slope
                if x <= boundary_x:
                    return i
            return len(lane_boundaries)  # 最右侧车道
        

        # 给radar_data中的每个点赋值车道ID
        lane_collection = group_lanes(filtered_trajectories, avg_x_positions)
        lane_boundaries = create_lane_boundary1(lane_collection)
        self.draw_lane_boundaries(lane_boundaries, lane_collection)
        
        lane_id_data = []
        for frame in radar_data:
            new_points = []
            for point in frame['points']:
                x, y, carid, cartype = point
                lane_id = find_lane_id(x, y, lane_boundaries)
                new_points.append([x, y, carid, lane_id, cartype])
            lane_id_data.append({'timestamp': frame['timestamp'], 'points': new_points, 'frame_idx':frame['frame_idx']})
        return lane_id_data

# 示例用法
# if __name__ == "__main__":
#     radar_data = np.load('/disk1/lubohan/mydata/20250110_04/cloest_radar_point_withlaneid.npy', allow_pickle=True).tolist()
#     radar_lane_id = RadarLaneID(png_path='/disk1/lubohan/mydata/20250110_04/radar_lane_boundary.png',lane_threshold=3)
#     lane_id_data= radar_lane_id.add_lane_id(radar_data)


