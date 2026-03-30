from PointMatch import PointMatch
from Yolov5_track.run_tracking_script_0206 import VideoProcessor
import numpy as np
from DataProcessor import DataProcessor
from FindHomography import FindHomograph
from Reproject import Reproject
from Visualize_reproject2video import Visualize_reproject2video
from Manual_annotate_Lane import AppLauncher
import os
from Statistic import ProjectionCalculator
import threading
import sys

class RVFusionProcessor:
  def __init__(self, source_video, source_radar,max_num_for_block=5, is_with_laneid=False, lane_width=3, window=20, max_missing=5, match_thresh=10):
    self.source_video = source_video
    self.lane_width = lane_width
    self.source_radar = source_radar
    self.window = window
    self.max_missing = max_missing
    self.match_thresh = match_thresh
    self.max_num_for_block = max_num_for_block
    self.is_with_laneid = is_with_laneid
    self.txt_file_path = os.path.splitext(source_video)[0] + '.txt'
    self.output_file_npy = os.path.splitext(source_video)[0] + '_cloest_img_point_withlaneid.npy'
    self.reprojection_radardata_save_path = os.path.join(os.path.dirname(source_radar), 'reprojection_radardata.npy')
    self.visualized_video_save_path = os.path.join(os.path.dirname(source_radar), 'reprojection_homography_video.avi')
    self.aligned_radardata_save_path = os.path.join(os.path.dirname(source_radar), 'cloest_radar_point_withlaneid.npy')
    self.result_file_path = os.path.splitext(self.source_video)[0] + '_result.npz '

  def process(self):
    # 视频跟踪处理
    vp = VideoProcessor()
    vp.run_tracking_script(self.source_video)

    # 雷达点云预处理
    radar_processor = DataProcessor(
      csv_path=self.source_radar,
      video_path=self.source_video,
      Lane_flag=self.is_with_laneid,
      lane_width=self.lane_width
    )
    # aligned_radar_data = radar_processor.preprocessV2
    aligned_radar_data = radar_processor.preprocessV3()

    # 进行可视化车道标注
    app_launcher = AppLauncher(self.txt_file_path, self.source_video, self.output_file_npy)
    app_launcher.run()

    
    # 点云匹配
    pm = PointMatch()
    radar_data = np.load(self.aligned_radardata_save_path, allow_pickle=True).tolist()
    image_data = np.load(self.output_file_npy, allow_pickle=True).tolist()
    result = pm.match_point_clouds(image_data, radar_data, window=self.window, max_missing=self.max_missing, match_thresh=self.match_thresh)
    print(result)
    # Save the result dictionary to a file
    # 提取键和值
    keys = np.array(list(result.keys()))
    values = np.array(list(result.values()))
    # 保存为 .npz 文件（多数组压缩格式）
    np.savez(self.result_file_path, keys=keys, values=values)

    # # 加载数据
    # loaded = np.load(self.result_file_path)
    # keys_loaded = loaded["keys"]
    # values_loaded = loaded["values"]  
    # result = dict(zip(keys_loaded, values_loaded))

    # Homography方法  位姿估计
    FH = FindHomograph()
    self.reprojection_error = float('inf')
    self.transform_matrix = np.ones((3, 3))
    for num_for_block in range(3, self.max_num_for_block+1):
      H, err = FH.findHomograph(result, radar_data, image_data, num_for_block)
      print(err)
      if err < self.reprojection_error:
        self.transform_matrix = H
        self.reprojection_error = err
    print(self.transform_matrix, self.reprojection_error)

    # PNP估计

    return self.transform_matrix, self.reprojection_error

  def visualize(self):
    # self.transform_matrix = np.array([[2.69474309e+04, 1.18925381e+04, 7.50035904e+03],
    #    [5.95581159e+03, 7.46513516e+03, 1.16049909e+05],
    #    [8.79871950e+00, 1.77764983e+01, 1.00000000e+00]])
    # 可视化
    reproject = Reproject(
      aligned_radar_data_withlaneid=np.load(self.aligned_radardata_save_path, allow_pickle=True).tolist(),
      reprojection_radardata_save_path=self.reprojection_radardata_save_path,
      extristricmatrix=self.transform_matrix,
    )
    radarpointonimg = reproject.homography_projection(self.transform_matrix)
    visualize = Visualize_reproject2video(
      txt_file_path=self.txt_file_path,
      video_path=self.source_video,
      radarpointonimg=radarpointonimg,
      visualized_video_save_path=self.visualized_video_save_path
    )
    visualize.visualize()

  def calculate_projection_ratio(self):
    calculator = ProjectionCalculator()
    ratio = calculator.calculate_projection_ratio(self.output_file_npy, self.reprojection_radardata_save_path)
    print(f"重投影点落入检测框的比率: {ratio}")

if __name__ == '__main__':
    cameramatrix = [[1503.3,0.00000000e+00,967.1598],
	[0.00000000e+00,1503.4,542.8821],
	[0.00000000e+00,0.00000000e+00,1.00000000e+00]]
    distcoeffs = [-0.5695,0.3340,0,0,0]
    
    rv = RVFusionProcessor(
        source_video="/disk1/lubohan/mydata/20250110_03/video_20250110_131723_scene03.avi",
        source_radar="/disk1/lubohan/mydata/20250110_03/car_state()_20250110_131721_scene03.csv",
        max_num_for_block=10,
        is_with_laneid=False,
        lane_width=3,
        window=20,
        max_missing=5,
        match_thresh=10
        )
    rv.process()
    rv.visualize()
    rv.calculate_projection_ratio()