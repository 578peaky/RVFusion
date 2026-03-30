import numpy as np
import cv2
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
from PNP import calculate_pnp
from PNP import refine_pose_from_2d_pointcloud
cameramatrix = [[1503.3,0.00000000e+00,967.1598],
	[0.00000000e+00,1503.4,542.8821],
	[0.00000000e+00,0.00000000e+00,1.00000000e+00]]
distcoeffs = [-0.5695,0.3340,0,0,0]
class FindHomograph:
    def __init__(self):
        """
        :param result:匹配字典
        :param num_for_block:每条车道取几个点
        """
        
    
    def create_data(self, result_dict, radar_data, image_data, num_for_block):
        self.source_points_2d = {lane_id:[[] for i in range(num_for_block)] for lane_id in result_dict}  # 雷达 2D 点
        self.target_points_2d = {lane_id:[[] for i in range(num_for_block)] for lane_id in result_dict}  # 图像 2D 点
        # 遍历所有图像帧数据
        # 第一次遍历：计算每条车道的 y 坐标范围
        lane_y_range = {lane_id: [float('inf'), float('-inf')] for lane_id in result_dict}  # {lane_id: [min_y, max_y]}

        for frame_data in image_data:
            y = frame_data[3]
            laneid = frame_data[-1]
            # 如果 laneid 不在 lane_y_range 中，跳过
            if laneid not in lane_y_range:
                continue

            # 更新当前车道的 y 坐标范围
            lane_y_range[laneid][0] = min(lane_y_range[laneid][0], y)
            lane_y_range[laneid][1] = max(lane_y_range[laneid][1], y)

        # 第二次遍历：将点云数据分配到上、中、下三个区域
        for frame_data in tqdm(image_data, desc="Processing calculate exparam..."):
            frameid, carid, x, y, laneid = frame_data[0], frame_data[1], frame_data[2], frame_data[3], frame_data[-1]
            radar_points = radar_data[frameid-1]['points']
            # 如果 laneid 不在 self.target_points_2d 中，跳过
            if laneid not in self.target_points_2d :
                continue
            if carid in result_dict.get(laneid):
                radar_carid = result_dict.get(laneid)[carid]
                # 在雷达点云中查找对应的 3D 点
                for point in radar_points:
                    if point[2] == radar_carid:
                        # 获取当前车道的 y 坐标范围
                        min_y, max_y = lane_y_range[laneid]

                        # 划分边界
                        block_bounds = np.linspace(min_y, max_y, num_for_block + 1)
                        for i in range(num_for_block):
                            if block_bounds[i] <= y < block_bounds[i + 1]:
                                self.target_points_2d[laneid][i].append((x, y))  # 下区域
                                self.source_points_2d[laneid][i].append((point[0], point[1]))
                                break
                        if y == max_y:
                            # 如果 y 等于 max_y，分配到最后一个块
                            self.target_points_2d[laneid][-1].append((x, y))  # 下区域
                            self.source_points_2d[laneid][-1].append((point[0], point[1]))
        
    def Ransac_homography_and_reprojection_error(self, source_points, target_points):
        """
        计算单应性矩阵和重投影误差
        :param source_points: 雷达点云 (n, 2)
        :param target_points: 图像点云 (n, 2)
        :return: 单应性矩阵, 重投影误差
        """
        # 计算单应性矩阵
        # H, _ = cv2.findHomography(source_points, target_points, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        H, _ = cv2.findHomography(source_points, target_points, method=cv2.LMEDS, ransacReprojThreshold=5.0)

        if H is None:
            return None, float('inf')
        
        # 计算重投影误差
        reprojected_points = cv2.perspectiveTransform(source_points[None], H)
        errors = np.linalg.norm(reprojected_points - target_points[None], axis=2)
        # 计算平均重投影误差
        avg_error = np.mean(errors)
        # 计算重投影误差
        return H, avg_error
    
    def OLS_homography_and_reprojection_error(self, num_for_block):
        # 获取最小的点数限制
                    
        min_points = float('inf')
        for lane_id in self.source_points_2d:
            for i in range(num_for_block):
                source_len = len(self.source_points_2d[lane_id][i])
                target_len = len(self.target_points_2d[lane_id][i])
                if source_len > 0 and target_len > 0:
                    min_points = min(min_points, source_len, target_len)
        
        # 计算变换矩阵
        homography_results = []

        for index in range(min_points):
            # 初始化采样点容器
            sampled_source_points = []  # 雷达点云
            sampled_target_points = []  # 图像点云

            # 遍历所有车道和所有 block
            for lane_id in self.source_points_2d.keys():
                for block_idx in range(num_for_block):  # 每个块各取一个
                    # 获取当前 block 的雷达和图像点云
                    source_block = self.source_points_2d[lane_id][block_idx]  # 雷达点云
                    target_block = self.target_points_2d[lane_id][block_idx]  # 图像点云

                    # 如果点数不足 n，跳过
                    if len(source_block) < 1 or len(target_block) < 1:
                        continue

                    # 按照索引列表采样点
                    sampled_source = np.array([source_block[index]] )  # 雷达点云
                    sampled_target = np.array([target_block[index]] )  # 图像点云

                    # 将采样点加入容器
                    sampled_source_points.extend(sampled_source)
                    sampled_target_points.extend(sampled_target)

            # 将采样点转换为 numpy 数组
            sampled_source_points = np.array(sampled_source_points)
            sampled_target_points = np.array(sampled_target_points)

            # 如果采样点不足，跳过当前轮次
            if len(sampled_source_points) < 4 or len(sampled_target_points) < 4:
                continue
            # 计算单应性矩阵
            def compute(source_points, target_points):
                H, _ = cv2.findHomography(source_points, target_points, method=0)
                if H is None:
                    return None, float('inf')
                
                # 计算重投影误差
                reprojected_points = cv2.perspectiveTransform(source_points[None], H)
                errors = np.linalg.norm(reprojected_points - target_points[None], axis=2)
                # 计算平均重投影误差
                avg_error = np.mean(errors)
                # 计算重投影误差
                return H, avg_error
            # 计算单应性矩阵和重投影误差
            H, error = compute(sampled_source_points, sampled_target_points)
            
            # 保存重投影误差
            if H is not None:
                homography_results.append({
                'H': H,
                'avg_error': error,
                
            })

        homography_results = sorted(homography_results, key=lambda x: x['avg_error'])       
        return homography_results[0]['H'], homography_results[0]['avg_error']

    def visualize_and_save(self, save_path_source, save_path_target):
        
        colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

        # 可视化雷达点云
        plt.figure(figsize=(10, 10))
        for lane_id, blocks in self.source_points_2d.items():
            for i, block in enumerate(blocks):
                block_points = np.array(block)
                if block_points.size > 0:
                    plt.scatter(block_points[:, 0], block_points[:, 1], c=colors[i % len(colors)], label=f'Lane {lane_id} Block {i}')
        plt.xlim(-20, 20)
        plt.title('Source Points (Radar)')
        plt.legend()
        plt.savefig(save_path_source)
        plt.close()

        # 可视化图像点云
        plt.figure(figsize=(10, 10))
        for lane_id, blocks in self.target_points_2d.items():
            for i, block in enumerate(blocks):
                block_points = np.array(block)
                if block_points.size > 0:
                    plt.scatter(block_points[:, 0], block_points[:, 1], c=colors[i % len(colors)], label=f'Lane {lane_id} Block {i}')
        plt.title('Target Points (Image)')
        plt.legend()
        plt.savefig(save_path_target)
        plt.close()
        return
    
    def compute_allpoint_reprojection_error(self, H, all_source_points, all_target_points):
        """
        计算单应性矩阵和重投影误差
        :param source_points: 雷达点云 (n, 2)
        :param target_points: 图像点云 (n, 2)
        :return: 单应性矩阵, 重投影误差
        """
        
        # 如果点数不足，返回无效结果
        if len(all_source_points) < 4 or len(all_target_points) < 4:
            return float('inf')
        """
        但用作衡量误差时用下面
        """
        # 计算重投影误差
        reprojected_points = cv2.perspectiveTransform(all_source_points[None], H)
        errors = np.linalg.norm(reprojected_points - all_target_points[None], axis=2)
        # 计算平均重投影误差
        avg_error = np.mean(errors)
        return avg_error
    
    def add_points(self):
        all_source_points = []
        all_target_points = []

        # 将所有车道和块的点云压缩成二维列表
        for lane_id in self.source_points_2d.keys():
            for block_idx in range(len(self.source_points_2d[lane_id])):
                all_source_points.extend(self.source_points_2d[lane_id][block_idx])
                all_target_points.extend(self.target_points_2d[lane_id][block_idx])

        # 转换为 numpy 数组
        all_source_points = np.array(all_source_points)
        all_target_points = np.array(all_target_points)
        return all_source_points, all_target_points

    def calculate_PNP(self, z = 0.6, init_matrix=None):
        """
        计算 PnP 位姿估计
        :param z: 雷达点云的 z 坐标
        :param init_matrix: 初始单应性矩阵
        :return: 位姿矩阵, 重投影误差
        """
        if init_matrix is not None:
            # 使用初始单应性矩阵进行 PnP 位姿估计
            matrix, error = refine_pose_from_2d_pointcloud(self.all_source_points, self.all_target_points, cameramatrix, distcoeffs, init_matrix=init_matrix, z=z)
            # 计算重投影误差
        else: matrix, error = calculate_pnp(self.all_source_points, self.all_target_points, cameramatrix, distcoeffs,z=z)
        return matrix, error
    
    def findHomograph(self, result_dict, radar_data, image_data, num_for_block):
        """
        迭代计算单应性矩阵和重投影误差
        :param min_dist:采样点最小距离
        :param num_iterations: 迭代次数
        :param num_for_block: 每个 block 采样的点数
        :return: 重投影误差数组
        """
        # 生成数据集
        self.create_data(result_dict, radar_data, image_data, num_for_block)
        self.all_source_points, self.all_target_points = self.add_points()
        # self.visualize_and_save('source_points.png', 'target_points.png')
        """最小二乘法估计"""
        # H,_ = self.OLS_homography_and_reprojection_error(num_for_block)
        # avg_error = self.compute_allpoint_reprojection_error(H, self.all_source_points, self.all_target_points)

        """Ransac/LMEDS估计"""
        H, avg_error = self.Ransac_homography_and_reprojection_error(self.all_source_points, self.all_target_points)
        """计算总的平均重投影误差"""
        return H, avg_error
    

# result = {2: {1: 19052.0, 3: 19250.0, 6: 19300.0, 10: 19349.0, 12: 19481.0, 14: 19459.0, 20: 19572.0, 25: 19608.0, 27: 19902.0, 30: 19944.0, 35: 19910.0, 39: 20038.0, 44: 20094.0, 45: 20367.0, 47: 20287.0, 48: 20459.0, 53: 21462.0, 58: 22605.0, 61: 22784.0, 64: 22788.0, 70: 23078.0, 72: 23057.0, 75: 23325.0, 77: 23257.0, 79: 23190.0, 86: 23646.0, 88: 23727.0, 90: 24207.0, 91: 24596.0, 93: 25013.0, 95: 25524.0, 104: 26073.0, 105: 26199.0, 107: 26328.0, 110: 26181.0, 111: 26381.0, 113: 26295.0, 116: 26557.0, 124: 26520.0, 129: 26861.0, 130: 26783.0, 141: 26753.0, 144: 27201.0, 150: 27827.0, 154: 28297.0, 158: 29232.0, 160: 29516.0, 162: 29492.0, 163: 29617.0, 164: 29455.0, 172: 29517.0, 173: 29863.0, 178: 29857.0, 180: 29954.0, 184: 30075.0, 185: 30134.0, 189: 30436.0, 190: 30452.0, 192: 30462.0, 194: 30478.0, 195: 30592.0, 196: 30714.0, 200: 30880.0, 204: 31515.0, 211: 32154.0, 214: 32533.0, 215: 32613.0, 217: 32669.0, 219: 32825.0, 222: 33030.0, 224: 33212.0, 227: 33377.0, 231: 33318.0, 235: 33354.0, 234: 33532.0, 249: 34094.0}, 1: {2: 19133.0, 5: 19208.0, 13: 19389.0, 17: 19490.0, 18: 19622.0, 26: 19883.0, 31: 19970.0, 57: 22623.0, 59: 22779.0, 63: 22798.0, 66: 22935.0, 76: 23141.0, 78: 23297.0, 82: 23686.0, 85: 23512.0, 96: 25622.0, 109: 26300.0, 112: 26418.0, 121: 26511.0, 126: 26679.0, 137: 26752.0, 153: 28046.0, 166: 29724.0, 169: 29769.0, 182: 29890.0, 201: 31162.0, 218: 32939.0, 220: 33113.0, 223: 33101.0, 225: 33130.0, 229: 33330.0, 232: 33405.0, 237: 33401.0, 240: 33511.0}, 3: {4: 19138.0, 8: 19238.0, 9: 19413.0, 15: 19483.0, 19: 19590.0, 24: 19614.0, 28: 19747.0, 32: 19869.0, 34: 19917.0, 38: 19951.0, 42: 20093.0, 46: 20159.0, 55: 22455.0, 60: 22611.0, 62: 22696.0, 71: 23110.0, 73: 23269.0, 74: 23317.0, 80: 23403.0, 84: 23554.0, 87: 23852.0, 94: 25117.0, 98: 25763.0, 103: 26122.0, 114: 26380.0, 118: 26431.0, 125: 26517.0, 127: 26848.0, 128: 26690.0, 135: 26676.0, 152: 27929.0, 165: 29611.0, 168: 29869.0, 170: 29755.0, 174: 29914.0, 177: 29828.0, 179: 29994.0, 183: 29956.0, 187: 30087.0, 191: 30287.0, 193: 30355.0, 221: 32913.0, 226: 33132.0, 228: 33503.0, 230: 33396.0, 233: 33306.0, 236: 33547.0, 238: 33708.0, 239: 33752.0}, 0: {89: 24253.0, 119: 26673.0, 159: 29454.0}}
# # Homography方法
# # num_for_block=2
# radar_data = np.load('/disk1/lubohan/mydata/20250110_01/cloest_radar_point_withlaneid.npy', allow_pickle=True).tolist()
# image_data = np.load('/disk1/lubohan/mydata/20250110_01/video_20250110_130106_scene02_cloest_img_point_withlaneid.npy', allow_pickle=True).tolist()
# FH = FindHomograph()

# for num_for_block in range(2, 4):
#     H, err = FH.findHomograph(result, radar_data, image_data, num_for_block)
    # print(num_for_block,err, H)
