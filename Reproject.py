import numpy as np
import cv2
import sys
import os

class Reproject:
    def __init__(self, aligned_radar_data_withlaneid, reprojection_radardata_save_path,
                 extristricmatrix):
        self.aligned_radar_data_withlaneid = aligned_radar_data_withlaneid
        self.reprojection_radardata_save_path = reprojection_radardata_save_path
        self.extristricmatrix = extristricmatrix
        
    
    def reproject_cv2(self, cameramatrix, distcoeffs):

        aligned_radar_data_withlaneid = self.aligned_radar_data_withlaneid
        reprojection_radardata_save_path = self.reprojection_radardata_save_path
        extristricmatrix = self.extristricmatrix
        cameramatrix = cameramatrix
        distcoeffs = distcoeffs

        
        radarpointonimg = []

        extristricmatrix  = np.array(extristricmatrix)
        cameramatrix = np.array(cameramatrix)
        distcoeffs = np.array(distcoeffs)

        # 遍历每个时间戳和点数据
        for rps in aligned_radar_data_withlaneid:
            timestamp = rps['timestamp']  # 提取时间戳
            points = np.array(rps['points'])  # 提取 points 部分，包含 [x, y, carId]

            if points.size == 0:  # 如果 points 为空
                radarpointonimg.append({'timestamp': timestamp, 'points': []})
                continue

            # 分离 x, y, carId
            xy_points = points[:, :2]  # 提取 [x, y]
            car_ids = points[:, 2]     # 提取 carId
            lane_ids = points[:, 3]    # 提取 laneId

            # 添加雷达点云 z = 0
            z_column = np.full(xy_points.shape[0], 0)  # 创建 z 值列
            points_3d = np.column_stack((xy_points, z_column))  # 拼接成 [x, y, z]

            # 从外参矩阵中提取旋转向量 rvec 和位移向量 tvec
            rvec = extristricmatrix[:3, :3]  # 提取旋转矩阵
            tvec = extristricmatrix[:3, 3]   # 提取平移向量

            # 将旋转矩阵转换为旋转向量 (rvec)
            rvec, _ = cv2.Rodrigues(rvec)  # 将旋转矩阵转换为旋转向量

            # 使用 cv2.projectPoints 进行投影
            projected_points, _ = cv2.projectPoints(points_3d, rvec, tvec, cameramatrix, distcoeffs)

            # 投影结果是一个 (N, 1, 2) 的数组, 转换为 (N, 2) 形式
            rp = projected_points.reshape(-1, 2)

            # 添加 carId 和 laneId 信息
            rp_with_carid = np.column_stack((rp, car_ids, lane_ids))  # 拼接 [x, y, carId, laneId]

            # 保存当前时间戳和转换后的点
            radarpointonimg.append({'timestamp': timestamp, 'points': rp_with_carid.tolist()})

        # 保存结果
        radarpointonimg = np.asarray(radarpointonimg, dtype=object)
        np.save(reprojection_radardata_save_path, radarpointonimg)

        return radarpointonimg


    def reproject_math(self, cameramatrix, distcoeffs):
        aligned_radar_data_withlaneid = self.aligned_radar_data_withlaneid
        reprojection_radardata_save_path = self.reprojection_radardata_save_path
        extristricmatrix = self.extristricmatrix
        cameramatrix = cameramatrix
        distcoeffs = distcoeffs

        radarpointonimg = []

        extristricmatrix  = np.array(extristricmatrix)
        cameramatrix = np.array(cameramatrix)

        # 遍历每个时间戳和点数据
        for rps in aligned_radar_data_withlaneid:
            timestamp = rps['timestamp']  # 提取时间戳
            points = np.array(rps['points'])  # 提取 points 部分，包含 [x, y, carId]

            if points.size == 0:  # 如果 points 为空
                radarpointonimg.append({'timestamp': timestamp, 'points': []})
                continue

            # 分离 x, y, carId 和 laneId
            xy_points = points[:, :2]  # 提取 [x, y]
            car_ids = points[:, 2]  # 提取 carId
            lane_ids = points[:, 3]  # 提取 laneId

            # 添加雷达点云 z = 0
            z_column = np.full(xy_points.shape[0], 0)  # 创建 z 值列
            points_3d = np.column_stack((xy_points, z_column))  # 拼接成 [x, y, z]

            # 从 ep 提取旋转矩阵 R 和平移向量 t
            R = extristricmatrix[:3, :3]  # 提取旋转矩阵
            t = extristricmatrix[:3, 3]  # 提取平移向量

            # 坐标转换
            camera_points = (np.array(R) @ points_3d.T).T + np.array(t)  # 应用旋转和平移
            rp = (np.array(cameramatrix) @ camera_points.T).T  # 投影到相机坐标系
            rp[:, 0], rp[:, 1] = rp[:, 0] / rp[:, 2], rp[:, 1] / rp[:, 2]  # 归一化

            # 添加 carId 和 laneId 信息
            rp_with_carid = np.column_stack((rp[:, :2], car_ids, lane_ids))  # 拼接 [x, y, carId, laneId]

            # 保存当前时间戳和转换后的点
            radarpointonimg.append({'timestamp': timestamp, 'points': rp_with_carid.tolist()})

        # 保存结果
        radarpointonimg = np.asarray(radarpointonimg, dtype=object)
        np.save(reprojection_radardata_save_path, radarpointonimg)

        return radarpointonimg

    def homography_projection(self,H):

        aligned_radar_data_withlaneid = self.aligned_radar_data_withlaneid

        radarpointonimg = []
        # 遍历每个时间戳和点数据
        for rps in aligned_radar_data_withlaneid:
            timestamp = rps['timestamp']  # 提取时间戳
            points = np.array(rps['points'])  # 提取 points 部分，包含 [x, y, carId]

            if points.size == 0:  # 如果 points 为空
                radarpointonimg.append({'timestamp': timestamp, 'points': []})
                continue

            # 分离 x, y, carId
            xy_points = points[:, :2]  # 提取 [x, y]
            car_ids = points[:, 2]  # 提取 carId
            lane_ids = points[:, 3]  # 提取 laneId

            # 提取前二维数据 points_2d 用于透视变换
            source_points_2d_np = xy_points  # 直接使用 [x, y] 数据

            # 使用 cv2.perspectiveTransform 进行投影
            H = cv2.Mat(H)
            projected_points = cv2.perspectiveTransform(source_points_2d_np[np.newaxis], H)[0]

            # 投影结果是一个 (N, 2) 的数组
            rp = projected_points.reshape(-1, 2)

            # 添加 carId 和 laneId 信息
            rp_with_carid = np.column_stack((rp, car_ids, lane_ids))  # 拼接 [x, y, carId, laneId]

            # 保存当前时间戳和转换后的点
            radarpointonimg.append({'timestamp': timestamp, 'points': rp_with_carid.tolist()})

        # 保存结果
        radarpointonimg = np.asarray(radarpointonimg, dtype=object)
        np.save(self.reprojection_radardata_save_path, radarpointonimg)


        return radarpointonimg
        # 示例输出第一个结果
        # print(radarpointonimg[0])

    # def debug(self):
    #     aligned_radar_data_withlaneid = self.aligned_radar_data_withlaneid
    #     reprojection_radardata_save_path = self.reprojection_radardata_save_path

    #     # 添加项目根目录到 sys.path
    #     project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    #     sys.path.append(project_root)


    #     from data.mydata.config_qiangji import cameramatrix, distcoeffs
    #     from algorithms.Ex_param import External_parameters

    #     # 初始化外参
    #     ep = External_parameters()
    #     ep.get_exparam(0, -9.2, 7, 0.33, 7.08, 0)

    #     radarpointonimg = []

    #     # 遍历每个时间戳和点数据
    #     for rps in aligned_radar_data_withlaneid:
    #         timestamp = rps['timestamp']  # 提取时间戳
    #         points = np.array(rps['points'])  # 提取 points 部分，包含 [x, y, carId]

    #         if points.size == 0:  # 如果 points 为空
    #             radarpointonimg.append({'timestamp': timestamp, 'points': []})
    #             continue

    #         # 分离 x, y, carId
    #         xy_points = points[:, :2]  # 提取 [x, y]
    #         car_ids = points[:, 2]  # 提取 carId
    #         lane_ids = points[:, 3]  # 提取Laneid

    #         # 添加雷达点云 z = 0
    #         z_column = np.full(xy_points.shape[0], 0)  # 创建 z 值列
    #         points_3d = np.column_stack((xy_points, z_column))  # 拼接成 [x, y, z]

    #         # 坐标转换
    #         camera_points = (np.array(ep.R) @ points_3d.T).T + np.array(ep.t)  # 应用旋转和平移
    #         rp = (np.array(cameramatrix) @ camera_points.T).T  # 投影到相机坐标系
    #         rp[:, 0], rp[:, 1] = rp[:, 0] / rp[:, 2], rp[:, 1] / rp[:, 2]  # 归一化

    #         # 添加 carId 信息
    #         rp_with_carid = np.column_stack((rp[:, :2], car_ids, lane_ids))  # 拼接 [x, y, carId, laneId]

    #         # 保存当前时间戳和转换后的点
    #         radarpointonimg.append({'timestamp': timestamp, 'points': rp_with_carid.tolist()})

    #     # 保存结果
    #     radarpointonimg = np.asarray(radarpointonimg, dtype=object)
    #     np.save(reprojection_radardata_save_path, radarpointonimg)

    #     # 示例输出第一个结果
    #     print(radarpointonimg[0])

    #     return radarpointonimg
    

# Example usage:


