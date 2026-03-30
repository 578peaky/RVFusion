"""sumary_line
pnp 位姿估计
"""
import numpy as np
import cv2
import sys

def calculate_pnp(radar_data, image_data, cameramatrix, distcoeffs, z=0.6, err=1):
    # 假设的相机内参和畸变系数
    K = np.array(cameramatrix)  # 相机内参
    diff = np.array(distcoeffs)  # 畸变系数

    # 初始化匹配点对
    matched_points_3d = []  # 雷达 3D 点
    matched_points_2d = []  # 图像 2D 点
    repro_err = sys.float_info.max
    best_transform_matrix = np.eye(4)

    # 遍历雷达数据和图像数据
    for radar_point, image_point in zip(radar_data, image_data):
        matched_points_3d.append([radar_point[0], radar_point[1], z])  # 添加 3D 点
        matched_points_2d.append(image_point)
    matched_points_3d = np.array(matched_points_3d, dtype=np.float32)
    matched_points_2d = np.array(matched_points_2d, dtype=np.float32)
    
    # PnP 位姿估计
    success, rvec, tvec = cv2.solvePnP(matched_points_3d, matched_points_2d, K, diff)

    if success:
        # 计算重投影误差
        projected_points, _ = cv2.projectPoints(matched_points_3d, rvec, tvec, K, diff)
        reprojection_error = np.linalg.norm(matched_points_2d - projected_points.squeeze(), axis=1).mean()
        # 将旋转向量 rvec 转换为 3x3 旋转矩阵
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        # 将旋转矩阵和平移向量填入 4x4 矩阵
        best_transform_matrix[:3, :3] = rotation_matrix  # 填充旋转部分
        best_transform_matrix[:3, 3] = tvec.reshape(-1)  # 填充平移部分
        repro_err = reprojection_error
           
    else:
        print("PnP failed.")

    return best_transform_matrix, repro_err


def refine_pose_from_2d_pointcloud(
    all_source_points,
    all_target_points,
    camera_matrix,
    dist_coeffs,
    init_matrix,
    z=0.0
):
    '''
    使用 PnP + LM 优化从雷达 2D 点云到图像的位姿变换。
    
    返回：
        refined_matrix: 优化后的 4x4 变换矩阵
        reproj_error: 重投影误差 (float)
    '''
    init_matrix = np.array(init_matrix, dtype=np.float32)  # (4, 4)
    camera_matrix = np.array(camera_matrix, dtype=np.float32)  # (3, 3)
    dist_coeffs = np.array(dist_coeffs, dtype=np.float32)  # (5,)
    # 构造 3D 雷达点 (x, y, z)
    obj_points = np.hstack([
        all_source_points,
        np.full((all_source_points.shape[0], 1), z)
    ]).astype(np.float32)  # (N, 3)

    # 图像点
    img_points = all_target_points.astype(np.float32)  # (N, 2)

    # 初始旋转和平移
    R_init = init_matrix[:3, :3]
    t_init = init_matrix[:3, 3].reshape(3, 1)
    rvec_init, _ = cv2.Rodrigues(R_init)

    # 粗略位姿估计
    success, rvec, tvec = cv2.solvePnP(
        obj_points, img_points,
        camera_matrix, dist_coeffs,
        rvec=rvec_init, tvec=t_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        raise RuntimeError("solvePnP failed to converge.")

    # 精细优化
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
    rvec_refined, tvec_refined = cv2.solvePnPRefineLM(
        obj_points, img_points,
        camera_matrix, dist_coeffs,
        rvec, tvec,
        criteria=criteria
    )

    # 得到旋转矩阵和平移向量
    R_refined, _ = cv2.Rodrigues(rvec_refined)
    t_refined = tvec_refined.reshape(3, 1)

    # 构造 4x4 变换矩阵
    refined_matrix = np.eye(4)
    refined_matrix[:3, :3] = R_refined
    refined_matrix[:3, 3] = t_refined[:, 0]

    # 计算重投影误差
    proj_points, _ = cv2.projectPoints(obj_points, rvec_refined, tvec_refined, camera_matrix, dist_coeffs)
    proj_points = proj_points.reshape(-1, 2)
    reproj_error = np.mean(np.linalg.norm(proj_points - img_points, axis=1))

    return refined_matrix, reproj_error
