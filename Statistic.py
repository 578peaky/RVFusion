import numpy as np

class ProjectionCalculator:
    def __init__(self, t=5):
        self.t = t

    def calculate_projection_ratio(self, img_points_file_path, radar_points_file_path):
        # 读取点云帧列表
        img_data = np.load(img_points_file_path, allow_pickle=True)
        radar_data = np.load(radar_points_file_path, allow_pickle=True)
        total_points = 0
        points_in_bbox = 0
        for frame in img_data:
            total_points += 1
            radar_frame = radar_data[frame[0] - 1]
            x_middle, y_middle, x_length, y_length = frame[2], frame[3], frame[4], frame[5]
            for point in radar_frame['points']:
                # 检测框中点像素坐标(x, y)，检测框长宽
                x, y = point[0], point[1]
                if x_middle - x_length / 2 - self.t <= x <= x_middle + x_length / 2 + self.t and \
                   y_middle - y_length / 2 - self.t <= y <= y_middle + y_length / 2 + self.t:
                    points_in_bbox += 1
                    break

        if total_points == 0:
            return 0

        return points_in_bbox / total_points

# Test
# file_img_points_file_path = '/disk1/lubohan/mydata/20250110_03/video_20250110_131723_scene03_cloest_img_point_withlaneid.npy'
# repro_radar_points_file_path = '/disk1/lubohan/mydata/20250110_03/reprojection_radardata.npy'
# calculator = ProjectionCalculator()
# ratio = calculator.calculate_projection_ratio(file_img_points_file_path, repro_radar_points_file_path)
# print(f"重投影点落入检测框的比率: {ratio:.2%}")