import argparse

import os
from typing import Self
# limit the number of cpus used by high performance libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
# os.environ["KMP_DUPLICATE_LIB_OK"]  =  "TRUE"
import sys
import platform
import platform
import numpy as np
from pathlib import Path
import torch
import torch.backends.cudnn as cudnn
import time

from shapely.geometry import Polygon
import numpy as np
import matplotlib.pyplot as plt

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # yolov5 strongsort root directory
WEIGHTS = ROOT / 'weights'

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
if str(ROOT / 'yolov5') not in sys.path:
    sys.path.append(str(ROOT / 'yolov5'))  # add yolov5 ROOT to PATH
if str(ROOT / 'trackers' / 'strongsort') not in sys.path:
    sys.path.append(str(ROOT / 'trackers' / 'strongsort'))  # add strong_sort ROOT to PATH

ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

import logging
from yolov5.models.common import DetectMultiBackend
from yolov5.utils.dataloaders import VID_FORMATS, LoadImages, LoadStreams
from yolov5.utils.general import (LOGGER, Profile, check_img_size, non_max_suppression, scale_boxes, check_requirements, cv2,
                                  check_imshow, xyxy2xywh, increment_path, strip_optimizer, colorstr, print_args, check_file)
from yolov5.utils.torch_utils import select_device, time_sync
from yolov5.utils.plots import Annotator, colors, save_one_box
from utils.segment.general import masks2segments, process_mask, process_mask_native
from trackers.multi_tracker_zoo import create_tracker

import math

class ImageProcessor:

    # 初始化类
    def __init__(self, input_file):
        """
        初始化类，接收输入文件和输出文件的路径

        :param input_file: 输入视频文档的路径
        :param output_file: 输出Kye Point文件的路径
        """
        self.input_file = input_file

        opt = self.parse_opt

        check_requirements(requirements=ROOT / 'requirements.txt', exclude=('tensorboard', 'thop'))

        self.run(**vars(opt))


    # 计算两点距离
    def calculate_distance(x1, y1, x2, y2):
        distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        return distance

    def calculate_iou(center1, width1, height1, center2, width2, height2):
        """
        计算两个框的交并比
        输入参数：
        center1: 第一个框的中心点坐标，形如 [x1, y1]
        width1: 第一个框的宽度
        height1: 第一个框的高度
        center2: 第二个框的中心点坐标，形如 [x2, y2]
        width2: 第二个框的宽度
        height2: 第二个框的高度
        返回值：
        iou: 交并比
        """
        # 转换为左上角和右下角点的坐标表示
        x1 = center1[0] - width1 / 2
        y1 = center1[1] - height1 / 2
        x2 = center1[0] + width1 / 2
        y2 = center1[1] + height1 / 2
        
        x3 = center2[0] - width2 / 2
        y3 = center2[1] - height2 / 2
        x4 = center2[0] + width2 / 2
        y4 = center2[1] + height2 / 2
        
        # 计算交集的面积
        intersection_area = max(0, min(x2, x4) - max(x1, x3)) * max(0, min(y2, y4) - max(y1, y3))
        
        # 计算并集的面积
        box1_area = width1 * height1
        box2_area = width2 * height2
        union_area = box1_area + box2_area - intersection_area
        
        # 计算交并比
        # iou = intersection_area / union_area
        iou = intersection_area / box1_area
        
        return iou

    ################################################################################################################################

    # 判断点是否在多边形区域内
    def is_point_in_polygon(polygon, point):
        n = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            if point[1] > min(p1y, p2y):
                if point[1] <= max(p1y, p2y):
                    if point[0] <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (point[1] - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or point[0] <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside



    ##############################################################################################################################
    # person_counted_id记录已经计数过的ID
    person_counted_id = []
    person_counted_in_id = []
    person_counted_out_id = []
    pre_person_counted_id_nums = 0
    id_in_or_out_10 = {}
    # person_count_in 进入人数
    person_count_in = 0
    # person_count_out 出去人数
    person_count_out = 0


    # 人数统计
    # {id:['INSIDE','INSIDE','INSIDE','INSIDE','INSIDE','OUTSIDE',OUTNSIDE']}
    def person_count_area(image_frame, new_frame_result, save_dir, frame_idx, count_in_and_out_nums, cam_ip, out_but_in_polygon):
        global pre_person_counted_id_nums
        global person_counted_id
        global person_count_in
        global person_count_out
        global person_counted_in_id
        global person_counted_out_id
        
        original_polygon = out_but_in_polygon
        # 创建Shapely中的Polygon对象
        polygon = Polygon(original_polygon)
        # 对多边形进行膨胀操作
        expanded_polygon = polygon.buffer(5, join_style=2)
        # 提取顶点坐标
        x_expanded, y_expanded = expanded_polygon.exterior.xy
        expanded_polygon = np.column_stack((x_expanded, y_expanded))
        # 打开文件，如果文件不存在则创建
        file = open(str(save_dir) + "//" + 'In_Out_Count.txt', 'a')

        new_nums = len(new_frame_result[0])

        if len(person_counted_id) > 30:
            person_counted_id.pop(0)

        new_frame_ids_s = []
        new_frame_ids = []
        for i in range(new_nums):
            new_frame_ids.append(new_frame_result[0][i][4])
        new_frame_ids_s.append(new_frame_ids)
        if len(new_frame_ids_s) <= 4:
            new_frame_ids_s.pop(0)

        # 遍历新帧和旧帧 ID相同时，判断是否在计数线两侧
        for i in range(new_nums):
            new_id = new_frame_result[0][i][4]
            if new_id not in self.id_in_or_out_10:
                self.id_in_or_out_10[new_id] = []
            new_cls = new_frame_result[0][i][5]
            new_conf = new_frame_result[0][i][6]
            x1 = int(new_frame_result[0][i][0])
            x2 = int(new_frame_result[0][i][2])
            y1 = int(new_frame_result[0][i][1])
            y2 = int(new_frame_result[0][i][3])
            new_mid_y = int((new_frame_result[0][i][1] + new_frame_result[0][i][3])/2.0)
            new_mid_x = int((new_frame_result[0][i][0] + new_frame_result[0][i][2])/2.0)
            new_h = int(new_frame_result[0][i][3] - new_frame_result[0][i][1])
            new_w = int(new_frame_result[0][i][2] - new_frame_result[0][i][0])   
            # 改为头部                 
            new_x = int(new_mid_x)
            new_y = int(y2)
            new_point = (new_x, new_y)
            if self.is_point_in_polygon(original_polygon, new_point):
                self.id_in_or_out_10[new_id].append("O")
            if (not self.is_point_in_polygon(expanded_polygon, new_point)):
                self.id_in_or_out_10[new_id].append("I")


            # 限制坐标在图像范围内
            height, width, _ = image_frame.shape
            x1 = min(max(1, x1), width -1)
            y1 = min(max(1, y1), height-1)
            x2 = max(min(width -1, x2), 1)
            y2 = max(min(height-1, y2), 1)


            for key in self.id_in_or_out_10.keys():
                if len(self.id_in_or_out_10[key]) > 51:
                    self.id_in_or_out_10[key].pop(0)

                IN_new_frame_ids_s = False
                for frame_ids in new_frame_ids_s:
                    if key in frame_ids:
                        IN_new_frame_ids_s = True

                if not IN_new_frame_ids_s:
                    id_in_or_out_10_len = len(self.id_in_or_out_10[key])
                    if id_in_or_out_10_len <= 2:
                        continue
                    if id_in_or_out_10_len >= 3 and id_in_or_out_10_len <= 4:
                        id_in_or_out_10_len_half = 2
                        count_in_and_out_nums = 1
                    if id_in_or_out_10_len >= 5 and id_in_or_out_10_len < 10:
                        id_in_or_out_10_len_half = int(id_in_or_out_10_len / 2)
                        count_in_and_out_nums = int(id_in_or_out_10_len_half / 1.5)
                    if id_in_or_out_10_len >= 10 and id_in_or_out_10_len <= 30:
                        id_in_or_out_10_len_half = int(id_in_or_out_10_len / 2)
                        count_in_and_out_nums = int(id_in_or_out_10_len_half / 1.5)
                    if id_in_or_out_10_len > 30:
                        id_in_or_out_10_len_half = int(id_in_or_out_10_len / 3)
                        count_in_and_out_nums = int(id_in_or_out_10_len_half / 1.5)

                    if key not in person_counted_in_id and key not in person_counted_id:
                        if self.id_in_or_out_10[key][:id_in_or_out_10_len_half].count("O") >= count_in_and_out_nums \
                            and self.id_in_or_out_10[key][-1 * id_in_or_out_10_len_half:].count("I") >= count_in_and_out_nums:
                            person_count_in +=1
                            person_counted_in_id.append(new_id)
                            person_counted_id.append(new_id)
                            if not os.path.exists(str(save_dir) + "//" + "Orginal_Images_IN"):
                                os.mkdir(str(save_dir) + "//" + "Orginal_Images_IN")
                            
                            # 保存原始图像，即要求复查的关键帧
                            cv2.imwrite(str(save_dir) + "//" + "Orginal_Images_IN" + "//" + cam_ip + "_Orginal_Images_IN_"
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", image_frame)
                            
                            # 写入内容到文件
                            file.write(cam_ip
                                        + "__IN_"
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                        + "\n")

                            # 保存裁剪图像
                            cropped_image = image_frame[y1:y2, x1:x2, :]
                            if not os.path.exists(str(save_dir) + "//" + "CUT_IN"):
                                os.mkdir(str(save_dir) + "//" + "CUT_IN")

                            cv2.imwrite(str(save_dir) + "//" + "CUT_IN" + "//" + cam_ip+ "_CUT__IN_" 
                                            + str(person_count_in).zfill(4) + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(i).zfill(4) + "_"  
                                            + str(new_id).zfill(4) + "_"
                                            + str(new_mid_x).zfill(4) + "_"
                                            + str(new_mid_y).zfill(4) + "_"
                                            + str(new_w).zfill(4) + "_"
                                            + str(new_h).zfill(4) + "_"
                                            + str(int(new_cls)).zfill(4) + "_"
                                            + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", cropped_image)
                            
                            # 保存标注的整个图像
                            # 在图像上绘制框和文字
                            cv2.rectangle(image_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(image_frame, "Mark_IN_" + str(person_count_in), (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
                            for i_polygon in range(len(out_but_in_polygon)):
                                cv2.line(image_frame, tuple(out_but_in_polygon[i_polygon]), tuple(out_but_in_polygon[(i_polygon + 1) % len(out_but_in_polygon)]), (0, 0, 255), thickness=4)
                            if not os.path.exists(str(save_dir) + "//" + "Mark_IN"):
                                os.mkdir(str(save_dir) + "//" + "Mark_IN")
                            cv2.imwrite(str(save_dir) + "//" + "Mark_IN" + "//" + cam_ip + "_MarK_IN_" 
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) 
                                        + ".jpg", image_frame)
                            print("_________________________________________" + str(person_count_in))
                    if key not in person_counted_out_id and key not in person_counted_id:  
                        if self.id_in_or_out_10[key][:id_in_or_out_10_len_half].count("I") >= count_in_and_out_nums \
                            and self.id_in_or_out_10[key][-1 * id_in_or_out_10_len_half:].count("O") >= count_in_and_out_nums:
                            person_count_out +=1
                            person_counted_out_id.append(new_id)
                            person_counted_id.append(new_id)
                            if not os.path.exists(str(save_dir) + "//" + "Orginal_Images_OUT"):
                                os.mkdir(str(save_dir) + "//" + "Orginal_Images_OUT")

                            cv2.imwrite(str(save_dir) + "//"  + "Orginal_Images_OUT" + "//" + cam_ip + "_Orginal_Images_OUT_" 
                                            + str(person_count_out).zfill(4) + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(i).zfill(4) + "_"  
                                            + str(new_id).zfill(4) + "_"
                                            + str(new_mid_x).zfill(4) + "_"
                                            + str(new_mid_y).zfill(4) + "_"
                                            + str(new_w).zfill(4) + "_"
                                            + str(new_h).zfill(4) + "_"
                                            + str(int(new_cls)).zfill(4) + "_"
                                            + str(new_conf.round(4)).zfill(6) 
                                            + ".jpg", image_frame)
                            
                            cropped_image = image_frame[y1:y2, x1:x2, :]
                            if not os.path.exists(str(save_dir) + "//" + "CUT_OUT"):
                                os.mkdir(str(save_dir) + "//" + "CUT_OUT")

                            cv2.imwrite(str(save_dir) + "//" + "CUT_OUT" + "//" + cam_ip + "_CUT_OUT_"
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", cropped_image)

                            file.write(cam_ip
                                        + "_OUT_"
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) + "\n")

                            # 在图像上绘制线条
                            # start_point = count_line[0]
                            # end_point = count_line[1]
                            # color = (0, 0, 255)  # 线条颜色（BGR格式）
                            # thickness = 2  # 线条宽度
                            # cv2.line(image_frame, start_point, end_point, color, thickness)
                            # 在图像上绘制框和文字
                            cv2.rectangle(image_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(image_frame, "Mark_OUT_" + str(person_count_out).zfill(4), (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
                            for i_polygon in range(len(out_but_in_polygon)):
                                cv2.line(image_frame, tuple(out_but_in_polygon[i_polygon]), tuple(out_but_in_polygon[(i_polygon + 1) % len(out_but_in_polygon)]), (0, 0, 255), thickness=4)

                            if not os.path.exists(str(save_dir) + "//" + "Mark_OUT"):
                                os.mkdir(str(save_dir) + "//" + "Mark_OUT")
                            cv2.imwrite(str(save_dir) + "//" + "Mark_OUT" + "//" + cam_ip + "_Mark_OUT_" 
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) 
                                        + ".jpg", image_frame)

                if IN_new_frame_ids_s:
                    id_in_or_out_10_len = len(self.id_in_or_out_10[key])
                    id_in_or_out_10_len_half = int(id_in_or_out_10_len / 3)
                    count_in_and_out_nums = int(id_in_or_out_10_len_half / 1.5)
                    if key not in person_counted_in_id and key not in person_counted_id and id_in_or_out_10_len >= 50:
                        if self.id_in_or_out_10[key][:id_in_or_out_10_len_half].count("O") >= count_in_and_out_nums \
                            and self.id_in_or_out_10[key][-1 * id_in_or_out_10_len_half:].count("I") >= count_in_and_out_nums:
                            person_count_in +=1
                            person_counted_in_id.append(new_id)
                            person_counted_id.append(new_id)
                            if not os.path.exists(str(save_dir) + "//" + "Orginal_Images_IN"):
                                os.mkdir(str(save_dir) + "//" + "Orginal_Images_IN")
                            
                            # 保存原始图像，即要求复查的关键帧
                            cv2.imwrite(str(save_dir) + "//" + "Orginal_Images_IN" + "//" + cam_ip + "_Orginal_Images_IN_"
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", image_frame)
                            
                            # 写入内容到文件
                            file.write(cam_ip
                                        + "__IN_"
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                        + "\n")

                            # 保存裁剪图像
                            cropped_image = image_frame[y1:y2, x1:x2, :]
                            if not os.path.exists(str(save_dir) + "//" + "CUT_IN"):
                                os.mkdir(str(save_dir) + "//" + "CUT_IN")

                            cv2.imwrite(str(save_dir) + "//" + "CUT_IN" + "//" + cam_ip+ "_CUT__IN_" 
                                            + str(person_count_in).zfill(4) + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(i).zfill(4) + "_"  
                                            + str(new_id).zfill(4) + "_"
                                            + str(new_mid_x).zfill(4) + "_"
                                            + str(new_mid_y).zfill(4) + "_"
                                            + str(new_w).zfill(4) + "_"
                                            + str(new_h).zfill(4) + "_"
                                            + str(int(new_cls)).zfill(4) + "_"
                                            + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", cropped_image)
                            
                            # 保存标注的整个图像
                            # 在图像上绘制框和文字
                            cv2.rectangle(image_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(image_frame, "Mark_IN_" + str(person_count_in), (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
                            for i_polygon in range(len(out_but_in_polygon)):
                                cv2.line(image_frame, tuple(out_but_in_polygon[i_polygon]), tuple(out_but_in_polygon[(i_polygon + 1) % len(out_but_in_polygon)]), (0, 0, 255), thickness=4)
                            if not os.path.exists(str(save_dir) + "//" + "Mark_IN"):
                                os.mkdir(str(save_dir) + "//" + "Mark_IN")
                            cv2.imwrite(str(save_dir) + "//" + "Mark_IN" + "//" + cam_ip + "_MarK_IN_" 
                                        + str(person_count_in).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) 
                                        + ".jpg", image_frame)
                            print("_________________________________________" + str(person_count_in))
                    if key not in person_counted_out_id and key not in person_counted_id and id_in_or_out_10_len >= 50:  
                        if self.id_in_or_out_10[key][:id_in_or_out_10_len_half].count("I") >= count_in_and_out_nums \
                            and self.id_in_or_out_10[key][-1 * id_in_or_out_10_len_half:].count("O") >= count_in_and_out_nums:
                            person_count_out +=1
                            person_counted_out_id.append(new_id)
                            person_counted_id.append(new_id)
                            if not os.path.exists(str(save_dir) + "//" + "Orginal_Images_OUT"):
                                os.mkdir(str(save_dir) + "//" + "Orginal_Images_OUT")

                            cv2.imwrite(str(save_dir) + "//"  + "Orginal_Images_OUT" + "//" + cam_ip + "_Orginal_Images_OUT_" 
                                            + str(person_count_out).zfill(4) + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(i).zfill(4) + "_"  
                                            + str(new_id).zfill(4) + "_"
                                            + str(new_mid_x).zfill(4) + "_"
                                            + str(new_mid_y).zfill(4) + "_"
                                            + str(new_w).zfill(4) + "_"
                                            + str(new_h).zfill(4) + "_"
                                            + str(int(new_cls)).zfill(4) + "_"
                                            + str(new_conf.round(4)).zfill(6) 
                                            + ".jpg", image_frame)
                            
                            cropped_image = image_frame[y1:y2, x1:x2, :]
                            if not os.path.exists(str(save_dir) + "//" + "CUT_OUT"):
                                os.mkdir(str(save_dir) + "//" + "CUT_OUT")

                            cv2.imwrite(str(save_dir) + "//" + "CUT_OUT" + "//" + cam_ip + "_CUT_OUT_"
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6)
                                            + ".jpg", cropped_image)

                            file.write(cam_ip
                                        + "_OUT_"
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) + "\n")

                            # 在图像上绘制线条
                            # start_point = count_line[0]
                            # end_point = count_line[1]
                            # color = (0, 0, 255)  # 线条颜色（BGR格式）
                            # thickness = 2  # 线条宽度
                            # cv2.line(image_frame, start_point, end_point, color, thickness)
                            # 在图像上绘制框和文字
                            cv2.rectangle(image_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(image_frame, "Mark_OUT_" + str(person_count_out).zfill(4), (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
                            for i_polygon in range(len(out_but_in_polygon)):
                                cv2.line(image_frame, tuple(out_but_in_polygon[i_polygon]), tuple(out_but_in_polygon[(i_polygon + 1) % len(out_but_in_polygon)]), (0, 0, 255), thickness=4)

                            if not os.path.exists(str(save_dir) + "//" + "Mark_OUT"):
                                os.mkdir(str(save_dir) + "//" + "Mark_OUT")
                            cv2.imwrite(str(save_dir) + "//" + "Mark_OUT" + "//" + cam_ip + "_Mark_OUT_" 
                                        + str(person_count_out).zfill(4) + "_"
                                        + str(frame_idx + 1).zfill(8) + "_" 
                                        + str(i).zfill(4) + "_"  
                                        + str(new_id).zfill(4) + "_"
                                        + str(new_mid_x).zfill(4) + "_"
                                        + str(new_mid_y).zfill(4) + "_"
                                        + str(new_w).zfill(4) + "_"
                                        + str(new_h).zfill(4) + "_"
                                        + str(int(new_cls)).zfill(4) + "_"
                                        + str(new_conf.round(4)).zfill(6) 
                                        + ".jpg", image_frame)
        if frame_idx % 250 == 0:
            import copy
            id_in_or_out_10_keys = copy.deepcopy(list(self.id_in_or_out_10.keys()))
            for key in id_in_or_out_10_keys:
                if key not in new_frame_ids:
                    del self.id_in_or_out_10[key]


    @torch.no_grad()
    def run(
            source='0',
            yolo_weights=WEIGHTS / 'yolov5m.pt',  # model.pt path(s),
            reid_weights=WEIGHTS / 'osnet_x0_25_msmt17.pt',  # model.pt path,
            tracking_method='strongsort',
            tracking_config=None,
            imgsz=(640, 640),  # inference size (height, width)
            count_line = [(0, 600), (2000, 1000)],
            out_but_in_polygon = [(750, 0), (750, 325), (930, 350), (930, 480), (1920, 480), (1920, 0)],
            VIP_polygon = [(0, 470), (420, 425), (660, 320), (180, 180)],
            cam_ip = '192.168.31.97',
            conf_thres=0.25,  # confidence threshold
            iou_thres=0.45,  # NMS IOU threshold
            max_det=1000,  # maximum detections per image
            device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
            show_vid=False,  # show results
            save_txt=False,  # save results to *.txt
            save_conf=False,  # save confidences in --save-txt labels
            save_crop=False,  # save cropped prediction boxes
            save_trajectories=False,  # save trajectories for each track
            save_vid=False,  # save confidences in --save-txt labels
            nosave=False,  # do not save images/videos
            classes=None,  # filter by class: --class 0, or --class 0 2 3
            agnostic_nms=False,  # class-agnostic NMS
            augment=False,  # augmented inference
            visualize=False,  # visualize features
            update=False,  # update all models
            project=ROOT / 'runs' / 'track',  # save results to project/name
            name='exp',  # save results to project/name
            exist_ok=False,  # existing project/name ok, do not increment
            line_thickness=2,  # bounding box thickness (pixels)
            hide_labels=False,  # hide labels
            hide_conf=False,  # hide confidences
            hide_class=False,  # hide IDs
            half=False,  # use FP16 half-precision inference
            dnn=False,  # use OpenCV DNN for ONNX inference
            vid_stride=1,  # video frame-rate stride
            retina_masks=False,
    ):

        source = str(source)
        save_img = not nosave and not source.endswith('.txt')  # save inference images
        is_file = Path(source).suffix[1:] in (VID_FORMATS)
        is_url = source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
        webcam = source.isnumeric() or source.endswith('.txt') or (is_url and not is_file)
        if is_url and is_file:
            source = check_file(source)  # download

        out_but_in_polygon = np.array(out_but_in_polygon)
        VIP_polygon = np.array(VIP_polygon)
        # Directories
        if not isinstance(yolo_weights, list):  # single yolo model
            exp_name = yolo_weights.stem
        elif type(yolo_weights) is list and len(yolo_weights) == 1:  # single models after --yolo_weights
            exp_name = Path(yolo_weights[0]).stem
        else:  # multiple models after --yolo_weights
            exp_name = 'ensemble'
        exp_name = name if name else exp_name + "_" + reid_weights.stem
        save_dir = increment_path(Path(project) / exp_name, exist_ok=exist_ok)  # increment run
        # save_dir = increment_path(Path('/disk2/chenxi_dingang/shanghaiweixing_1111') / exp_name, exist_ok=exist_ok)
        (save_dir / 'tracks' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

        # Load model
        device = select_device(device)
        is_seg = '-seg' in str(yolo_weights)
        model = DetectMultiBackend(yolo_weights, device=device, dnn=dnn, data=None, fp16=half)
        stride, names, pt = model.stride, model.names, model.pt
        imgsz = check_img_size(imgsz, s=stride)  # check image size

        # Dataloader
        if webcam:
            show_vid = check_imshow()
            dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
            nr_sources = len(dataset)
        else:
            dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt)
            nr_sources = 1
        vid_path, vid_writer, txt_path = [None] * nr_sources, [None] * nr_sources, [None] * nr_sources

        # Create as many strong sort instances as there are video sources
        tracker_list = []
        for i in range(nr_sources):
            tracker = create_tracker(tracking_method, tracking_config, reid_weights, device, half)
            tracker_list.append(tracker, )
            if hasattr(tracker_list[i], 'model'):
                if hasattr(tracker_list[i].model, 'warmup'):
                    tracker_list[i].model.warmup()
        outputs = [None] * nr_sources

        # Run tracking
        #model.warmup(imgsz=(1 if pt else nr_sources, 3, *imgsz))  # warmup
        seen, windows, dt = 0, [], (Profile(), Profile(), Profile(), Profile())
        curr_frames, prev_frames = [None] * nr_sources, [None] * nr_sources
        
    ##############################################################################################################################
        ################################跟踪结果保存#################################
        # 实验证明，如果只取相邻几帧，人流量统计会存在误差
        # all_frames_tracks_results 保存前面的跟踪结果
        all_frames_tracks_results = []
    ##############################################################################################################################

        for frame_idx, (path, im, im0s, vid_cap, s) in enumerate(dataset):
            im_Original = im0s
            # if frame_idx % 3 == 0:
            #     continue
            # # 店外区域
            # out_but_in_polygon = np.array([(int(im0s.shape[1]/4), 0), \
            #                         (int(im0s.shape[1]/4), int(im0s.shape[0]/2)),\
            #                         (int(im0s.shape[1]*3/4), int(im0s.shape[0]/2)),\
            #                         (int(im0s.shape[1]*3/4), 0)])
            # # VIP_polygon 设置为正中心四边形
            # VIP_polygon = np.array([(int(im0s.shape[1]/4), int(im0s.shape[0]/2)), \
            #                         (int(im0s.shape[1]/4), int(im0s.shape[0]*3/4)),\
            #                         (int(im0s.shape[1]*3/4), int(im0s.shape[0]*3/4)),\
            #                         (int(im0s.shape[1]*3/4), int(im0s.shape[0]/2))])
            
            with dt[0]:
                im = torch.from_numpy(im).to(device)
                im = im.half() if half else im.float()  # uint8 to fp16/32
                im /= 255.0  # 0 - 255 to 0.0 - 1.0
                if len(im.shape) == 3:
                    im = im[None]  # expand for batch dim

            # Inference
            with dt[1]:
                visualize = increment_path(save_dir / Path(path[0]).stem, mkdir=True) if visualize else False
                if is_seg:
                    pred, proto = model(im, augment=augment, visualize=visualize)[:2]
                else:
                    pred = model(im, augment=augment, visualize=visualize)

            # Apply NMS
            with dt[2]:
                if is_seg:
                    pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det, nm=32)
                else:
                    pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
                

            # Process detections
    ##############################################################################################################################
            ################################跟踪参数#################################
            # new_frame_tracks_results 保存的是一帧的跟踪结果
            new_frame_tracks_results = []
    ##############################################################################################################################

            for i, det in enumerate(pred):  # detections per image
                seen += 1
                if webcam:  # nr_sources >= 1
                    p, im0, _ = path[i], im0s[i].copy(), dataset.count
                    p = Path(p)  # to Path
                    s += f'{i}: '
                    txt_file_name = p.name
                    save_path = str(save_dir / p.name)  # im.jpg, vid.mp4, ...
                else:
                    p, im0, _ = path, im0s.copy(), getattr(dataset, 'frame', 0)
                    p = Path(p)  # to Path
                    # video file
                    if source.endswith(VID_FORMATS):
                        txt_file_name = p.stem
                        save_path = str(save_dir / p.name)  # im.jpg, vid.mp4, ...
                    # folder with imgs
                    else:
                        txt_file_name = p.parent.name  # get folder name containing current img
                        save_path = str(save_dir / p.parent.name)  # im.jpg, vid.mp4, ...
                curr_frames[i] = im0

                # txt_path = str(save_dir / 'tracks' / txt_file_name)  # im.txt
                # txt_path = os.path.join(os.path.dirname(str(source)), txt_file_name) + ".txt"
                txt_path = os.path.join(os.path.dirname(str(source)), txt_file_name) + "_imgkeypoint.txt"
                if os.path.exists(txt_path) and frame_idx == 0:
                    os.remove(txt_path)
                s += '%gx%g ' % im.shape[2:]  # print string
                imc = im0.copy() if save_crop else im0  # for save_crop

                annotator = Annotator(im0, line_width=line_thickness, example=str(names))

                # ###############################################################################################
                # # original_polygon = np.array([(750, 0), (750, 325), (930, 350), (930, 480), (1920, 480), (1920, 0)])
                # # 绘制店内外边界
                # for i_polygon in range(len(out_but_in_polygon)):
                #     cv2.line(im0, tuple(out_but_in_polygon[i_polygon]), tuple(out_but_in_polygon[(i_polygon + 1) % len(out_but_in_polygon)]), (0, 0, 255), thickness=4)
                # # VIP
                # # polygon = np.array([(0, 470), (420, 425), (660, 320), (180, 180)])
                # polygon = VIP_polygon
                # # 绘制多边形边界
                # for i_polygon in range(len(polygon)):
                #     cv2.line(im0, tuple(polygon[i_polygon]), tuple(polygon[(i_polygon + 1) % len(polygon)]), (0, 255, 0), thickness=4)
                # # 在点旁边绘制文本
                # cv2.putText(im0, 'VIP_AREA', (int(im0.shape[0]/2), int(im0.shape[1]/2)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)  
                # ###############################################################################################

                if hasattr(tracker_list[i], 'tracker') and hasattr(tracker_list[i].tracker, 'camera_update'):
                    if prev_frames[i] is not None and curr_frames[i] is not None:  # camera motion compensation
                        tracker_list[i].tracker.camera_update(prev_frames[i], curr_frames[i])

                # im0_0_0 = annotator.result()
                if det is not None and len(det):
                    if is_seg:
                        # scale bbox first the crop masks
                        if retina_masks:
                            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # rescale boxes to im0 size
                            masks = process_mask_native(proto[i], det[:, 6:], det[:, :4], im0.shape[:2])  # HWC
                        else:
                            masks = process_mask(proto[i], det[:, 6:], det[:, :4], im.shape[2:], upsample=True)  # HWC
                            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # rescale boxes to im0 size
                    else:
                        det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()  # rescale boxes to im0 size

                    # Print results
                    for c in det[:, 5].unique():
                        n = (det[:, 5] == c).sum()  # detections per class
                        s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                    # pass detections to strongsort
                    with dt[3]:
                        outputs[i] = tracker_list[i].update(det.cpu(), im0)


                    if len(outputs[i]) > 0:
    ##############################################################################################################################
                        new_frame_tracks_results.append(outputs[i])
    ##############################################################################################################################
                        for j, (output) in enumerate(outputs[i]):
        
                            COVER = False
                            MAX_AREA = False
                            MIN_AREA = False
                            W2H = False
                            bbox = output[0:4]
                            id = output[4]
                            cls = output[5]
                            conf = output[6]
                            bbox_x = int((output[0] + output[2]) / 2)
                            bbox_y = int((output[1] +output[3]) / 2)
                            bbox_w = int(output[2] - output[0])
                            bbox_h = int(output[3] - output[1])
                            cv2.circle(im0, (bbox_x, bbox_y), 3, (0, 0, 255), -1)

                            iou_list = []
                            # for k, (output) in enumerate(outputs[i]):
                            #     if k == j:
                            #         continue
                            #     bbox_1 = output[0:4]
                            #     id_1 = output[4]
                            #     cls_1 = output[5]
                            #     conf_1 = output[6]
                            #     bbox_x_1 = int((output[0] + output[2]) / 2)
                            #     bbox_y_1 = int((output[1] +output[3]) / 2)
                            #     bbox_w_1 = int(output[2] - output[0])
                            #     bbox_h_1 = int(output[3] - output[1]) 
                            #     iou = calculate_iou([bbox_x, bbox_y], bbox_w, bbox_h, [bbox_x_1, bbox_y_1], bbox_w_1, bbox_h_1)
                            #     iou_list.append(iou)
                            #     # print("交并比为：", iou)
                            # if sum(iou_list) > 0.25:
                            #     COVER = True
                            # if bbox_w/bbox_h > 0.25 and bbox_w/bbox_h < 1.0:
                            #     W2H = True

                            # im0
                            ##############################################################################################################################
                            ##############################################################################################################################
                            # 需要保存txt文件，每一行分别是 frame_idx + 1(帧序号), j（这个帧的第几个目标）, id（跟踪结构）, bbox_left, bbox_top, bbox_w, bbox_h, cls, conf
                            result_IN = False
                            # ###############################################################################################################################                 
                            x = int(bbox_x)
                            y = int(output[3])
                            point = (x, y)
                            polygon = VIP_polygon
                            # 判断点是否在多边形内部
                            result_IN = self.is_point_in_polygon(polygon, point)
                            # cv2.putText(im0, 'IN', (bbox_x_1, bbox_y_1), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)
                            ###############################################################################################################################
                            # if result_IN:
                            #     # 在图像上标记点
                            #     cv2.circle(im0, point, 5, (0, 255, 0), -1)
                            #     # 在点旁边绘制文本
                            #     cv2.putText(im0, 'IN', (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)
                            # ##########################################################################################################################                        if is_point_in_polygon(original_polygon, point):
                            # if is_point_in_polygon(out_but_in_polygon, point):
                            #     # 在图像上标记点
                            #     cv2.circle(im0, point, 5, (0, 255, 0), -1)
                            #     # 在点旁边绘制文本
                            #     cv2.putText(im0, 'O', (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)
                            # else:
                            #     # 在图像上标记点
                            #     cv2.circle(im0, point, 5, (0, 255, 0), -1)
                            #     # 在点旁边绘制文本
                            #     cv2.putText(im0, 'I', (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)
                            
                            
                            if save_txt:
                                # to MOT format
                                bbox_x = (output[0] + output[2]) / 2
                                bbox_y = (output[1] +output[3]) / 2
                                bbox_w = output[2] - output[0]
                                bbox_h = output[3] - output[1]
                                # Write MOT compliant results to file
                                ####################################################################
                                # with open(txt_path + '.txt', 'a') as f:
                                #     if result_IN:
                                #         f.write(cam_ip + " "
                                #             + str(frame_idx + 1).zfill(8) + " " 
                                #             + str(j).zfill(4) + " "  
                                #             + str(id).zfill(4) + " "
                                #             + str(int(bbox_x)).zfill(4) + " "
                                #             + str(int(bbox_y)).zfill(4) + " "
                                #             + str(int(bbox_w)).zfill(4) + " "
                                #             + str(int(bbox_h)).zfill(4) + " "
                                #             + str(int(cls)).zfill(4) + " "
                                #             + str(conf.round(4)).zfill(6) + " "
                                #             + "IN_1" + "\n")
                                #     else:
                                #         f.write(cam_ip + " "
                                #                 + str(frame_idx + 1).zfill(8) + " " 
                                #                 + str(j).zfill(4) + " "  
                                #                 + str(id).zfill(4) + " "
                                #                 + str(int(bbox_x)).zfill(4) + " "
                                #                 + str(int(bbox_y)).zfill(4) + " "
                                #                 + str(int(bbox_w)).zfill(4) + " "
                                #                 + str(int(bbox_h)).zfill(4) + " "
                                #                 + str(int(cls)).zfill(4) + " "
                                #                 + str(conf.round(4)).zfill(6) + "\n")
                                ####################################################################
                                with open(txt_path, 'a') as f:
                                    if result_IN:
                                        f.write(str(frame_idx + 1).zfill(8) + " "   
                                            + str(id).zfill(4) + " "
                                            + str(int(bbox_x)).zfill(4) + " "
                                            + str(int(bbox_y)).zfill(4) + " "
                                            + str(int(bbox_w)).zfill(4) + " "
                                            + str(int(bbox_h)).zfill(4) + " "
                                            + str(int(cls)).zfill(4) + " "
                                            + str(conf.round(4)).zfill(6) + " "
                                            + "\n")
                                        print(str(frame_idx + 1).zfill(8) + " "   
                                                + str(id).zfill(4) + " "
                                                + str(int(bbox_x)).zfill(4) + " "
                                                + str(int(bbox_y)).zfill(4) + " "
                                                + str(int(bbox_w)).zfill(4) + " "
                                                + str(int(bbox_h)).zfill(4) + " "
                                                + str(int(cls)).zfill(4) + " "
                                                + str(conf.round(4)).zfill(6) + " "
                                                + "\n")
                                    else:
                                        f.write(str(frame_idx + 1).zfill(8) + " " 
                                                + str(id).zfill(4) + " "
                                                + str(int(bbox_x)).zfill(4) + " "
                                                + str(int(bbox_y)).zfill(4) + " "
                                                + str(int(bbox_w)).zfill(4) + " "
                                                + str(int(bbox_h)).zfill(4) + " "
                                                + str(int(cls)).zfill(4) + " "
                                                + str(conf.round(4)).zfill(6) + "\n")
                                        print(str(frame_idx + 1).zfill(8) + " "   
                                                + str(id).zfill(4) + " "
                                                + str(int(bbox_x)).zfill(4) + " "
                                                + str(int(bbox_y)).zfill(4) + " "
                                                + str(int(bbox_w)).zfill(4) + " "
                                                + str(int(bbox_h)).zfill(4) + " "
                                                + str(int(cls)).zfill(4) + " "
                                                + str(conf.round(4)).zfill(6) + " "
                                                + "\n")
    ##############################################################################################################################

                            if save_vid or save_crop or show_vid:  # Add bbox to image
                                c = int(cls)  # integer class
                                id = int(id)  # integer id
                                # label = None if hide_labels else (f'{id} {names[c]}' if hide_conf else \
                                #     (f'{id} {conf:.2f}' if hide_class else f'{id} {names[c]} {conf:.2f}'))
                                label = (f'{id}')
                                color = colors(c, True)
                                annotator.box_label(bbox, label, color=color)
                                if is_seg:
                                    # Mask plotting
                                    annotator.masks(
                                        masks,
                                        colors=[colors(x, True) for x in det[:, 5]],
                                        im_gpu=torch.as_tensor(im0, dtype=torch.float16).to(device).permute(2, 0, 1).flip(0).contiguous() /
                                        255 if retina_masks else im[i]
                                    )
                                if save_trajectories and tracking_method == 'strongsort':
                                    q = output[7]
                                    tracker_list[i].trajectory(im0, q, color=color)


                                ##############################################################################################################################
                                # 保存裁剪结果：
                                # 主要是新建文件夹（命名为ID），实际可能需要再加地点和摄像头IP地址
                                # 根据原始图像， x,y.w,h 裁剪图像,保存到对应的文件夹中
                                # 这里实现较复杂， 实际功能很简单（如下代码）

                                # def crop_image(image_path, x, y, w, h):
                                #     # 读取原始图像
                                #     image = cv2.imread(image_path)
                                #     # 裁剪图像
                                #     cropped_image = image[y:y+h, x:x+w]
                                #     # 显示裁剪后的图像
                                #     cv2.imshow('Cropped Image', cropped_image)
                                #     cv2.waitKey(0)
                                #     cv2.destroyAllWindows()
                                # # 示例: 裁剪原始图像 "image.jpg"，起始点坐标为 (100, 100)，裁剪区域宽度和高度为 (200, 200)
                                # crop_image("image.jpg", 100, 100, 200, 200)

                                # 未来可能根据实际情况对 w h 进行缩放，如 w = 0.98 * w， h = 0.98 * h

                                if save_crop and (not COVER) and W2H:
                                    # txt_file_name = path.split("\\")[-1].split(".")[0]
                                    txt_file_name = os.path.basename(path).split(".")[0]
                                    bbox = np.array(bbox)
                                    if result_IN:
                                        save_one_box(bbox.astype(np.int16), im_Original, file = save_dir / 'IN_AREA' / txt_file_name / names[c] / f'{id}' /  
                                                (cam_ip + "_"
                                                + str(frame_idx + 1).zfill(8) + "_" 
                                                + str(j).zfill(4) + "_"  
                                                + str(id).zfill(4) + "_"
                                                + str(bbox_x).zfill(4) + "_"
                                                + str(bbox_y).zfill(4) + "_"
                                                + str(bbox_w).zfill(4) + "_"
                                                + str(bbox_h).zfill(4) + "_"
                                                + str(int(cls)).zfill(4) + "_"
                                                + str(conf.round(4)).zfill(6) + "_"
                                                + "IN_1" + f'.jpg'), BGR=True)
                                    if frame_idx%5 == 0 and result_IN:
                                        save_one_box(bbox.astype(np.int16), im_Original, file = save_dir / 'save_crops' / txt_file_name / names[c] / f'{id}' /  
                                            (cam_ip + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(j).zfill(4) + "_"  
                                            + str(id).zfill(4) + "_"
                                            + str(int(bbox_x)).zfill(4) + "_"
                                            + str(int(bbox_y)).zfill(4) + "_"
                                            + str(int(bbox_w)).zfill(4) + "_"
                                            + str(int(bbox_h)).zfill(4) + "_"
                                            + str(int(cls)).zfill(4) + "_"
                                            + str(conf.round(4)).zfill(6) + "_" 
                                            + "IN_1"
                                            + f'.jpg'), BGR=True)
                                    elif frame_idx%5 == 0 and not result_IN:
                                        save_one_box(bbox.astype(np.int16), im_Original, file = save_dir / 'save_crops' / txt_file_name / names[c] / f'{id}' /  
                                            (cam_ip + "_"
                                            + str(frame_idx + 1).zfill(8) + "_" 
                                            + str(j).zfill(4) + "_"  
                                            + str(id).zfill(4) + "_"
                                            + str(int(bbox_x)).zfill(4) + "_"
                                            + str(int(bbox_y)).zfill(4) + "_"
                                            + str(int(bbox_w)).zfill(4) + "_"
                                            + str(int(bbox_h)).zfill(4) + "_"
                                            + str(int(cls)).zfill(4) + "_"
                                            + str(conf.round(4)).zfill(6)
                                            + f'.jpg'), BGR=True)
                                    ##############################################################################################################################
                else:   
                    pass
                    #tracker_list[i].tracker.pred_n_update_all_tracks()
                    
                # # Stream results
                im0 = annotator.result()
                img0_0 = im0

            # #################################################################################################
            # # 添加文字
            # global person_count_in
            # global person_count_out
            # text = "IN:"+str(person_count_in)+"  "+"ONT:"+str(person_count_out)
            # org = (int(im0.shape[1]/2), 100)  # 文字起始位置
            # font = cv2.FONT_HERSHEY_SIMPLEX  # 字体类型
            # font_scale = 2  # 字体大小
            # color = (0, 0, 255)  # 文字颜色（BGR格式）w
            # thickness = 4  # 文字线条宽度
            # cv2.putText(img0_0, text, org, font, font_scale, color, thickness)
            # ############################################################################################################
            
            # ############################################################################################################
            # # 接待判断模块
            # if len(new_frame_tracks_results) > 0 and len(new_frame_tracks_results[0]) > 0:
            #     for a in range(len(new_frame_tracks_results[0])):
            #         output = new_frame_tracks_results[0][a]
            #         bbox = output[0:4]
            #         id = output[4]
            #         cls = output[5]
            #         conf = output[6]
            #         bbox_x = int((output[0] + output[2]) / 2)
            #         bbox_y = int((output[1] +output[3]) / 2)
            #         bbox_w = int(output[2] - output[0])
            #         bbox_h = int(output[3] - output[1])
            #         for b in range(a+1, len(new_frame_tracks_results[0])):
            #             output = new_frame_tracks_results[0][b]
            #             b_bbox = output[0:4]
            #             b_id = output[4]
            #             b_cls = output[5]
            #             b_conf = output[6]
            #             b_bbox_x = int((output[0] + output[2]) / 2)
            #             b_bbox_y = int((output[1] +output[3]) / 2)
            #             b_bbox_w = int(output[2] - output[0])
            #             b_bbox_h = int(output[3] - output[1])
            #             two_point_distance = math.sqrt((b_bbox_y - bbox_y) ** 2 + (b_bbox_x - bbox_x) ** 2)

            #             # 距离判断还需要优化
            #             if (two_point_distance < (b_bbox_h + bbox_h)/3) and \
            #                  (two_point_distance < (b_bbox_w + bbox_w) * 1.075):
            #                 # 在图像上绘制线条
            #                 start_point = (bbox_x, bbox_y)
            #                 end_point = (b_bbox_x, b_bbox_y)
            #                 color = (255, 0, 0)  # 线条颜色（BGR格式）
            #                 thickness = 2  # 线条宽度
            #                 cv2.line(img0_0, start_point, end_point, color, thickness)
            # ##############################################################################################################################
                
                # 不用像这里实现这个麻烦，只是按帧把结果保存
                # Save results (image with detections)
                if save_vid:
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path = str(Path(save_path).with_suffix('.mp4'))  # force *.mp4 suffix on results videos
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    try:
                        vid_writer[i].write(im0)
                    except:
                        vid_writer.release()
            ##############################################################################################################################
            if show_vid:
                if platform.system() == 'Linux' and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                    cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                # cv2.imshow(str(p), im0)
                cv2.imshow(str(p), img0_0)
                if cv2.waitKey(1) == ord('q'):  # 1 millisecond
                    exit()
                prev_frames[i] = curr_frames[i]
                
            # Print total time (preprocessing + inference + NMS + tracking)
            LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{sum([dt.dt for dt in dt if hasattr(dt, 'dt')]) * 1E3:.1f}ms")

            # if len(one_frame_tracks_results) > 0:

            ##########################################################################################################################################


            ##############################################################################################################################
            # 最新一帧和其前面的25帧跟踪结果做对比，来判断是否进出
            # all_frames_tracks_results.append(new_frame_tracks_results)
            # if len(all_frames_tracks_results) >= 25:
            #     old_frame_result = all_frames_tracks_results.pop(0)
            #     if len(new_frame_tracks_results) > 0 and len(old_frame_result) > 0:
            #         # person_count(im_Original, new_frame_tracks_results, old_frame_result, save_dir, frame_idx, count_line, cam_ip)
            #         # out_but_in_polygon = np.array([(750, 0), (750, 325), (930, 350), (930, 480), (1920, 480), (1920, 0)])
            #         person_count_area(im_Original, new_frame_tracks_results, old_frame_result, save_dir, frame_idx, count_line, cam_ip, out_but_in_polygon)


            # 判断是否进出
            if len(new_frame_tracks_results) > 0:
                count_in_and_out_nums = 5
                self.person_count_area(im_Original, new_frame_tracks_results, save_dir, frame_idx, count_in_and_out_nums, cam_ip, out_but_in_polygon)
    ##############################################################################################################################


        # Print results
        t = tuple(x.t / seen * 1E3 for x in dt)  # speeds per image
        LOGGER.info(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS, %.1fms {tracking_method} update per image at shape {(1, 3, *imgsz)}' % t)
        if save_txt or save_vid:
            s = f"\n{len(list((save_dir / 'tracks').glob('*.txt')))} tracks saved to {save_dir / 'tracks'}" if save_txt else ''
            LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")
        if update:
            strip_optimizer(yolo_weights)  # update model (to fix SourceChangeWarning)


    def parse_opt(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--yolo-weights', nargs='+', type=Path, default='/home/lubohan/RVFusion/server/1/Yolov5_track/best.pt', help='model.pt path(s)')
        parser.add_argument('--reid-weights', type=Path, default=R'')
        parser.add_argument('--tracking-method', type=str, default='bytetrack', help='strongsort, ocsort, bytetrack')
        parser.add_argument('--tracking-config', type=Path, default=None)
        parser.add_argument('--source', type=str, default=self.input_file, help='file/dir/URL/glob, 0 for webcam') 
        # parser.add_argument('--source', type=str, default='/disk2/lubohan/video_20250110_130106_scene02.avi', help='file/dir/URL/glob, 0 for webcam')  
        # parser.add_argument('--source', type=str, default=R'rtsp://admin:1234qwer@192.168.1.64:554/Streaming/Channels/101', help='file/dir/URL/glob, 0 for webcam')  
        parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')
        parser.add_argument('--count_line', nargs='+', type=list, default=[(640, 0),(2000, 400)], help='crowd flow counting line, 现只支持两个点Y值相同')
        # 逆时针依次顺序标定店外区域顶点
        parser.add_argument('--out_but_in_polygon', type=list, default=[(678, 0), (705, 666), (2393, 768), (2560, 0)])
        parser.add_argument('--VIP_polygon', type=list, default=[(0, 0), (0, 1), (1, 1), (0, 1)])
        parser.add_argument('--cam_ip', type=str, default='192.168.31.97')
        # parser.add_argument('--count_line', nargs='+', type=int, default=[(0, 600),(2000, 1000)], help='crowd flow counting line, 现只支持两个点Y值相同')
        # parser.add_argument('--count_line', nargs='+', type=int, default=[(0, 1080),(2560, 360)], help='crowd flow counting line, 现只支持两个点Y值相同')
        parser.add_argument('--conf-thres', type=float, default=0.45, help='confidence threshold')
        parser.add_argument('--iou-thres', type=float, default=0.25, help='NMS IoU threshold')
        parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
        parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
        parser.add_argument('--show-vid', default=False, action='store_true' , help='display tracking video results')
        parser.add_argument('--save-txt', default=True, action='store_true', help='save results to *.txt')
        parser.add_argument('--save-conf', default=True, action='store_true', help='save confidences in --save-txt labels')
        parser.add_argument('--save-crop', default=True, action='store_true', help='save cropped prediction boxes')
        parser.add_argument('--save-trajectories', default=True, action='store_true', help='save trajectories for each track')
        parser.add_argument('--save-vid', default=True, action='store_true', help='save video tracking results')
        parser.add_argument('--nosave', default=False, action='store_true', help='do not save images/videos')
        # class 0 is person, 1 is bycicle, 2 is car... 79 is oven
        parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --classes 0, or --classes 0 2 3')
        parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
        parser.add_argument('--augment', action='store_true', help='augmented inference')
        parser.add_argument('--visualize', action='store_true', help='visualize features')
        parser.add_argument('--update', action='store_true', help='update all models')
        parser.add_argument('--project', default="/disk2/lubohan", help='save results to project/name')
        parser.add_argument('--name', default='video_20250110_130106_scene02', help='save results to project/name')
        parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
        parser.add_argument('--line-thickness', default=2, type=int, help='bounding box thickness (pixels)')
        parser.add_argument('--hide-labels', default=False, action='store_true', help='hide labels')
        parser.add_argument('--hide-conf', default=False, action='store_true', help='hide confidences')
        parser.add_argument('--hide-class', default=False, action='store_true', help='hide IDs')
        parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
        parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
        parser.add_argument('--vid-stride', type=int, default=1, help='video frame-rate stride')
        parser.add_argument('--retina-masks', action='store_true', help='whether to plot masks in native resolution')
        opt = parser.parse_args()
        opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
        opt.tracking_config = ROOT / 'trackers' / opt.tracking_method / 'configs' / (opt.tracking_method + '.yaml')
        print_args(vars(opt))
        return opt

