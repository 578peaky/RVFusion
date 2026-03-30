from collections import defaultdict
import cv2
import numpy as np
from datetime import datetime, timedelta
from tqdm import tqdm  # 导入 tqdm 模块
import pandas as pd

class Visualize_reproject2video:
    def __init__(self, video_path, txt_file_path, radarpointonimg, visualized_video_save_path):
        self.txt_file_path = txt_file_path
        self.video_path = video_path
        self.radarpointonimg = radarpointonimg
        self.visualized_video_save_path = visualized_video_save_path
        
    def visualize(self):
        video_path = self.video_path
        radarpointonimg = self.radarpointonimg
        visualized_video_save_path = self.visualized_video_save_path
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        # 读取 txt 文件并保存成列表
        def read_txt_to_list(file_path):
            data_list = defaultdict(list)
            with open(file_path, 'r') as file:
                for line in file:
                    values = line.strip().split()
                    key = int(values[0])  # 使用 values[0] 作为键
                    value = [int(values[2]), int(values[3]), int(values[4]), int(values[5])]  # 使用 2, 3, 4, 5 作为值
                    data_list[key].append(value)  # 将值插入到对应键的列表中
            return data_list
        radar_data_list = read_txt_to_list(self.txt_file_path)

        # 检查视频文件是否成功打开
        if not cap.isOpened():
            print("无法打开视频文件")
        else:
            frame_index = 0  # 视频帧索引

            # 创建视频输出对象
            # output_path = '/home/lubohan/RVFusion/server/AlignFrame/annotated_video4_3.avi'
            # output_path = '/home/lubohan/RVFusion/server/AlignFrame/reproject_video_withcarid_laneid.avi'
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(visualized_video_save_path, fourcc, fps, (width, height))

            # 使用 tqdm 显示进度条
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 视频总帧数

            with tqdm(total=total_frames, desc="Processing frames") as pbar:
                while True:
                    ret, frame = cap.read()  # 读取一帧
                    if not ret:
                        break  # 如果没有更多帧，退出循环
                    # 从 radar_data_list 中获取当前帧+1的检测框数据
                    detections = radar_data_list.get(frame_index + 1, [])  # 获取 frame_index+1 的检测框数据
                    for detection in detections:
                        x, y, box_width, box_height = detection
                        x, y, box_width, box_height = int(x), int(y), int(box_width), int(box_height)
                        # 确保检测框在图像范围内
                        if 0 <= x < width and 0 <= y < height:
                            # 绘制检测框
                            top_left = (x - box_width // 2, y - box_height // 2)
                            bottom_right = (x + box_width // 2, y + box_height // 2)
                            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)  # 绿色框

                    # 从 radarpointonimg 获取对应帧的点云数据
                    points = radarpointonimg[frame_index]['points']  # 获取当前帧的 'points' 数据
                    for point in points:
                        x, y, car_id, lane_id = int(point[0]), int(point[1]), int(point[2]), int(point[3])

                        # 选择车道 ID 对应的颜色
                        if lane_id == 0:
                            color = (0, 255, 0)  # 车道0，绿色
                        elif lane_id == 1:
                            color = (255, 0, 0)  # 车道1，蓝色
                        elif lane_id == 2:
                            color = (0, 0, 255)  # 车道2，红色
                        else:
                            color = (255, 255, 255)  # 默认，白色

                        if 0 <= x < width and 0 <= y < height:  # 确保点在图像范围内
                            # 在图像上画点
                            cv2.circle(frame, (x, y), 5, color, -1)  # 画对应颜色的圆点
                            # 在点附近显示 carId 和 laneId
                            cv2.putText(
                                frame, f"CarID: {car_id} LaneID: {lane_id}", (x + 10, y - 10),  # 显示 carId 和 laneId
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                            )

                    # 将带有注释的帧写入输出视频
                    out.write(frame)

                    # 更新进度条
                    pbar.update(1)
                    frame_index += 1  # 更新帧索引

            # 释放资源
            cap.release()
            out.release()
            cv2.destroyAllWindows()

        print("注释视频保存到:", visualized_video_save_path)



# # 示例用法
# from Reproject import Reproject

# extristricmatrix=np.array([[-6.13913586e+01,-5.52813871e+01,6.80468172e+02],
#  [ 4.28925094e+00,-3.24427796e+01,-2.74703650e+01],
#  [ 1.16450941e-02,-8.18831467e-02,1.00000000e+00]], dtype=np.float32),
# reproject = Reproject(
#   aligned_radar_data_withlaneid=np.load('/disk1/lubohan/mydata/20250328_03_/cloest_radar_point_withlaneid.npy', allow_pickle=True).tolist(),
#   reprojection_radardata_save_path='/disk1/lubohan/mydata/20250328_03_/reprojection_radardata.npy',
#   extristricmatrix=extristricmatrix,
# )
# radarpointonimg = reproject.homography_projection(extristricmatrix)

# visualized_video_save_path = '/disk1/lubohan/mydata/20250328_03_/reprojection_homography_video.avi'
# visualizer = Visualize_reproject2video(
#     txt_file_path='/disk1/lubohan/mydata/20250328_03_/video_20250328_154008.txt',    
#     video_path='/disk1/lubohan/mydata/20250328_03_/video_20250328_154008.avi',
#     radarpointonimg=radarpointonimg,
#     visualized_video_save_path=visualized_video_save_path
# )
# visualizer.visualize()