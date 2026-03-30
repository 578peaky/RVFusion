import sys
import cv2
from PyQt5.QtCore import Qt, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QMainWindow
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QProgressDialog
from PyQt5.QtCore import Qt  # 导入 Qt 枚举类
import numpy as np
from PyQt5.QtCore import QThread


class Widget(QWidget):
    exit_signal = pyqtSignal(str, int)  # 定义信号，传递字符串和整数
    def __init__(self, txt_file_path, video_file_path, output_file_npy):
        super().__init__()

        # 打开视频文件
        cap = cv2.VideoCapture(video_file_path)

        # 检查视频是否成功打开
        if not cap.isOpened():
            print("无法打开视频文件")
            exit()

        # 读取第一帧
        ret, frame = cap.read()

        self.origin_img = frame

        # 如果已经点击了导入图像，则置为True
        self.is_export_img = False


        # 用于保存线性延伸后的车道线
        self.extended_groups = None

        # 初始化点击点列表
        self.points = []
        self.lane_group = []
        self.zoom_factor = 1.0
        self.img_result_flag = False

        self.setWindowTitle("车道线视觉图像划分")
        self.setStyleSheet("background-color: lightblue;")  # 设置背景颜色为淡蓝色

        # 创建按钮
        self.pushButton = QPushButton("导入图像", self)
        self.pushButton.clicked.connect(lambda: self.show_image())  # 连接按钮点击事件

        self.pushButton2 = QPushButton("完成标注", self)
        self.pushButton2.clicked.connect(lambda: self.divide_lane(txt_file_path, output_file_npy))

        self.pushButton3 = QPushButton("重新标注", self)
        self.pushButton3.clicked.connect(lambda: self.reset())

        self.pushButton4 = QPushButton("退出", self)
        self.pushButton4.clicked.connect(lambda: self.exit_program())

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.pushButton)
        button_layout.addWidget(self.pushButton2)
        button_layout.addWidget(self.pushButton3)
        button_layout.addWidget(self.pushButton4)

        # 创建标签显示坐标和像素值
        self.lbl_pos = QLabel(self)
        self.lbl_pix = QLabel(self)

        # 创建布局
        layout = QVBoxLayout()
        layout.addLayout(button_layout)

        pos_layout = QHBoxLayout()
        pos_layout.addWidget(self.lbl_pos)
        pos_layout.addWidget(self.lbl_pix)

        layout.addLayout(pos_layout)
        self.setLayout(layout)

        # 激活鼠标跟踪
        self.setMouseTracking(True)

        # 初始时，图片不可见
        self.img = None
        self.lbl_pic = None
        self.click_pos = None  # 用于存储点击位置

        # 假设有一些要返回的值
        self.some_value = "mission complete"
        self.another_value = 0

    def exit_program(self):
        # 发送信号，通知 MainWindow 退出，并传递值
        self.exit_signal.emit(self.some_value, self.another_value)

        # 关闭 Widget（但这不会关闭 MainWindow）
        self.close()

    # reset 方法定义
    def reset(self):
        # 销毁 self.img 和 self.img_result
        self.img = self.origin_img.copy()
        self.img_result = self.origin_img.copy()

        self.img_result_flag = False
        self.lane_group.clear()
        self.points.clear()

        height, width, channel = self.img.shape
        bytes_per_line = 3 * width
        q_image = QImage(self.img.data, width, height, bytes_per_line, QImage.Format_BGR888)

        # Convert QImage to QPixmap
        pixmap = QPixmap.fromImage(q_image)

        # Resize the pixmap to fit the label and maintain aspect ratio
        pixmap = pixmap.scaled(self.lbl_pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)

        # Set the updated pixmap on the QLabel
        self.lbl_pic.setPixmap(pixmap)

        # 可以在这里添加其他需要重置的操作
        print("图像已重置")

    def show_image(self):
        # 判断是否需要跳过执行
        if self.is_export_img:
            return  # 如果 is_export_img 为 True，跳过后续代码

        self.is_export_img = True
        # 加载图像
        self.img = self.origin_img.copy()

        self.img_result = self.origin_img.copy()

        # 获取图像尺寸并设置 QLabel 大小
        height, width, _ = self.img.shape
        self.lbl_pic = QLabel(self)
        self.lbl_pic.setFixedSize(width, height)  # 设置 QLabel 的固定大小为图像大小
        self.set_image()

        # 将图像标签添加到布局
        self.layout().insertWidget(1, self.lbl_pic)

        # 激活鼠标跟踪
        self.lbl_pic.setMouseTracking(True)


    def linear_interpolation(self, x1, y1, x2, y2, y_min, y_max):
        """
        这个方法用于将车道线延伸到 y_min 和 y_max。
        :param x1, y1: 第一个点的坐标
        :param x2, y2: 第二个点的坐标
        :param y_min, y_max: 延伸到的 y 坐标范围
        :return: 延伸后的线段的 4 个点 (x_min, y_min, x_max, y_max)
        """
        if x2 != x1:  # 非竖直线
            # 计算延伸到y_min和y_max的x坐标
            x_min = x1 + (y_min - y1) * (x2 - x1) / (y2 - y1)
            x_max = x1 + (y_max - y1) * (x2 - x1) / (y2 - y1)
        else:
            x_min = x1
            x_max = x1
        return x_min, y_min, x_max, y_max

    def add_info(self, input_file_path, output_file_npy,extended_groups):

        # 计算文件中的行数，以便计算进度
        total_lines = sum(1 for line in open(input_file_path, 'r'))

        # 创建并显示进度条弹窗
        progress_dialog = QProgressDialog("正在处理数据，请稍候...", "取消", 0, total_lines, self)
        progress_dialog.setWindowModality(Qt.WindowModal)  # 设置为模态窗口
        progress_dialog.setValue(0)  # 初始化进度值为 0
        progress_dialog.show()

        data = []

        with open(input_file_path, 'r') as file:
            line_number = 0
            for line in file:
                parts = line.split()
                x = int(parts[2])  # 提取第三列，即x坐标
                y = int(parts[3])  # 提取第四列，即y坐标

                # 判断该点属于哪条车道
                lane_number = -1  # 默认值，如果点不在任何车道内
                for i in range(0, len(extended_groups) - 1):  # 每两个相邻的线段构成一个车道
                    # 获取当前车道的四个端点
                    x1, y1, x2, y2 = extended_groups[i]
                    x3, y3, x4, y4 = extended_groups[i + 1]

                    # 创建多边形轮廓：四个点
                    contour = np.array([(x1, y1), (x2, y2), (x4, y4), (x3, y3)], dtype=np.int32)

                    # 使用cv2.pointPolygonTest判断点是否在多边形内
                    result = cv2.pointPolygonTest(contour, (x, y), False)

                    # 如果返回值大于0，说明点在多边形内部
                    if result >= 0:
                        lane_number = i  # 车道编号为当前车道的索引
                        break

                # 在原有行末尾添加车道线编号
                line = line.strip()  # 去除行尾的换行符
                if lane_number != -1:
                    line += f" {lane_number}\n"
                else:
                    line += " -1\n"  # 如果没有找到车道线，添加 -1 作为标记

                # 处理完车道信息后，调用 process_line 进行后续处理
                processed_line = self.process_line(line)
                data.append(processed_line)

                # 更新进度条
                line_number += 1
                progress_dialog.setValue(line_number)

        # 只保留类别号为 1、2、3 的数据点
        filtered_data = [item for item in data if item[6] in {1, 2, 3}]

        # 将处理后的数据转换为 numpy 格式并保存为 npy 文件
        # data_array = np.array(data, dtype=object)

        # 转换为 numpy 数组
        data_array = np.array(filtered_data, dtype=object)

        image = self.origin_img.copy()

        # 遍历data中的每个数据
        for entry in data:
            # 获取像素点和车道id
            x, y = int(entry[2]), int(entry[3])  # 第3和第4个元素是像素点
            lane_id = entry[-1]  # 最后一个元素是车道id

            # 为每个车道id指定不同的颜色（这里使用不同的颜色为车道编号）
            if lane_id == -1:
                color = (255, 0, 0)  # 红色，用于表示没有找到车道的点
            else:
                # 生成随机颜色（或者根据车道id使用不同的颜色）
                color = (0, 255, 0)  # 绿色，表示已找到车道的点

            # 绘制每个点到图像上
            cv2.circle(image, (x, y), 2, color, -1)  # 在图像上画一个半径为5的圆，表示一个点

            # 如果需要，可以在每个点旁边显示车道ID
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image, str(lane_id), (x + 5, y - 5), font, 0.5, color, 1, cv2.LINE_AA)

        # 保存图像到指定路径
        output_image_path = '/home/lubohan/RVFusion/server/manualAnnotate/output_image.png'  # 你可以根据需要修改输出路径
        cv2.imwrite(output_image_path, image)

        np.save(output_file_npy, data_array)
        print(f"数据已保存到 {output_file_npy}")

        # 关闭进度条
        progress_dialog.setValue(total_lines)
        progress_dialog.close()

    def process_line(self, line):
        # 按空格分割每一行
        items = line.strip().split()

        # 将前 7 列转换为整数，第 8 列转换为浮点数，最后一列是 laneid
        processed_items = [int(item) for item in items[:-2]] + [float(items[-2])] + [int(items[-1])]

        # 处理 laneid
        # if processed_items[-1] == 0:
        #     processed_items[-1] = 2
        # elif processed_items[-1] in [2, 3]:
        #     processed_items[-1] = 0
        # 1 和 -1 保持不变

        return processed_items

    def divide_lane(self, input_file_path, output_file_npy):

        # Define the colors for each group
        colors = [
            (0, 0, 255),  # Red
            (0, 165, 255),  # Orange
            (0, 255, 255),  # Yellow
            (0, 255, 0),  # Green
            (75, 0, 130),  # Indigo
            (255, 0, 0),  # Blue
            (255, 0, 255)  # Purple
        ]

        # Step 1: Separate lines into positive and negative slopes
        positive_slope_lines = []
        negative_slope_lines = []

        sorted_lines_with_slopes = []

        for line in self.lane_group:
            x1, y1, x2, y2 = line
            if x2 == x1:  # Avoid vertical lines (undefined slope)
                slope = 90
            else:
                slope = (y2 - y1) / (x2 - x1)

            if slope >= 0:
                positive_slope_lines.append((line, slope))  # Store positive slope lines
            else:
                negative_slope_lines.append((line, slope))  # Store negative slope lines

        # Step 2: Sort the positive slope lines (from smallest to largest slope)
        # positive_slope_lines.sort(key=lambda x: x[1])
        positive_slope_lines.sort(key=lambda x: x[1], reverse=True)

        # Step 3: Sort the negative slope lines (from smallest to largest slope)
        negative_slope_lines.sort(key=lambda x: x[1])

        # Step 4: Combine both sorted lists (positive slopes first, then negative slopes)
        # sorted_lines_with_slopes = positive_slope_lines + negative_slope_lines
        sorted_lines_with_slopes =  negative_slope_lines + positive_slope_lines

        # 1. 计算y_min和y_max
        y_values = []
        with open(input_file_path, 'r') as file:
            for line in file:
                parts = line.split()  # 按空格分隔每一行
                y = int(parts[3])  # 提取第4个元素，即y坐标
                y_values.append(y)

        y_min = min(y_values)
        y_max = max(y_values)

        extended_groups = []  # 存储延伸后的车道线

        # 2. 延伸每条车道线到y_min和y_max处并绘制
        for idx, line in enumerate(sorted_lines_with_slopes):
            x1, y1, x2, y2 = line[0]

            # 使用线性插值计算延伸后的坐标
            x_min, y_min_ext, x_max, y_max_ext = self.linear_interpolation(x1, y1, x2, y2, y_min, y_max)
            extended_groups.append((x_min, y_min_ext, x_max, y_max_ext))

            # 计算斜率
            if x_max != x_min:
                slope = (y_max_ext - y_min_ext) / (x_max - x_min)
            else:
                slope = float('inf')  # 竖直线，斜率无穷大

            # 3. 在image上绘制延伸后的车道线
            # color = (0, 255, 0)  # 绿色车道线
            color = colors[idx % len(colors)]  # Cycle through the colors if there are more than 7 groups
            cv2.line(self.img_result, (int(x_min), int(y_min_ext)), (int(x_max), int(y_max_ext)), color, 2)

            # 4. 标注斜率
            slope_text = f"Slope: {slope:.2f}"
            text_position = (int((x_min + x_max) / 2), int((y_min_ext + y_max_ext) / 2) - 10)  # 文字居中略上
            cv2.putText(self.img_result, slope_text, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # 5. 标注extended_groups索引
            index_text = f"Idx: {idx}"
            text_position_idx = (int((x_min + x_max) / 2), int((y_min_ext + y_max_ext) / 2) + 10)  # 文字居中略下
            cv2.putText(self.img_result, index_text, text_position_idx, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        self.add_info(input_file_path, output_file_npy, extended_groups)

        # Step 7: After drawing the lines, update the QLabel with the new image
        # Convert the updated img_result (BGR) to QImage
        height, width, channel = self.img_result.shape
        bytes_per_line = 3 * width
        q_image = QImage(self.img_result.data, width, height, bytes_per_line, QImage.Format_BGR888)

        # Convert QImage to QPixmap
        pixmap = QPixmap.fromImage(q_image)

        # Resize the pixmap to fit the label and maintain aspect ratio
        pixmap = pixmap.scaled(self.lbl_pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)

        # Set the updated pixmap on the QLabel
        self.lbl_pic.setPixmap(pixmap)

        self.img_result_flag = True

        # 保存灰度图像到指定路径
        # save_path = '/home/lubohan/RVFusion/server/manualAnnotate/image_rsult.jpg'  # 替换为你想保存的路径和文件名
        # cv2.imwrite(save_path, self.img_result)

    def set_image(self, zoom_factor=1.0):
        """调整图像的显示大小并应用缩放因子"""
        # 获取原始图像的高度和宽度
        height, width, channel = self.img.shape
        bytes_per_line = 3 * width

        # 计算新的图像尺寸
        new_width = int(width * zoom_factor)  # 根据缩放因子计算新的宽度
        new_height = int(height * zoom_factor)  # 根据缩放因子计算新的高度

        # 设置 QLabel 的大小以适应新的图像尺寸
        self.lbl_pic.setFixedSize(new_width, new_height)

        # 已经点击过完成标注
        if self.img_result_flag:
            # 将图像转换为 QImage 格式
            q_image = QImage(self.img_result, width, height, bytes_per_line, QImage.Format_BGR888)

        # 还没有点击过完成标注
        else:
            q_image = QImage(self.img.data, width, height, bytes_per_line, QImage.Format_BGR888)



        # 转换为 QPixmap
        pixmap = QPixmap.fromImage(q_image)

        # 缩放 pixmap
        pixmap = pixmap.scaled(new_width, new_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        # 设置 QLabel 显示图像
        self.lbl_pic.setPixmap(pixmap)

    def mouseMoveEvent(self, event):
        if self.img is None or self.lbl_pic is None:  # 确保图像已经加载
            return

        pt = event.pos()
        rect = self.lbl_pic.geometry()

        if rect.contains(pt):  # 检查是否在标签内
            pic_point = QPoint(pt.x() - rect.x(), pt.y() - rect.y())  # 获取相对坐标
            self.lbl_pos.setText(f"(x:{pic_point.x()}, y:{pic_point.y()})")

    def mousePressEvent(self, event):
        """处理鼠标点击事件，在点击位置画一个红点并显示坐标"""
        if self.img is None or self.lbl_pic is None:  # 确保图像已经加载
            return

        pt = event.pos()
        rect = self.lbl_pic.geometry()

        if rect.contains(pt):  # 检查是否在标签内
            # 计算相对于图像的坐标
            # zoom_factor = self.lbl_pic.pixmap().width() / self.lbl_pic.width()
            # pic_point = QPoint(int((pt.x() - rect.x()) * zoom_factor), int((pt.y() - rect.y()) * zoom_factor))

            # 使用 self.zoom_factor 计算相对于图像的坐标
            # pic_point = QPoint(
            #     int((pt.x() - rect.x()) * self.zoom_factor),
            #     int((pt.y() - rect.y()) * self.zoom_factor)
            # )

            pic_point = QPoint(
                int((pt.x() - rect.x())/self.zoom_factor ),
                int((pt.y() - rect.y())/self.zoom_factor )
            )

            # 存储点击位置
            self.click_pos = pic_point  # 存储点击位置
            self.points.append(pic_point)

            # 在图像上绘制红点
            self.draw_red_dot(pic_point)

            # 每点击两个点，画一条连线
            if len(self.points) == 2:
                # 存储两个点的坐标 (x1, y1, x2, y2)
                x1, y1 = self.points[0].x(), self.points[0].y()
                x2, y2 = self.points[1].x(), self.points[1].y()
                self.lane_group.append((x1, y1, x2, y2))  # 将坐标以 (x1, y1, x2, y2) 的形式存储到 lane_group

                # 绘制连接线
                self.draw_line_between_points(self.points[0], self.points[1])

                # 清空 points 列表
                self.points.clear()

            # 更新坐标显示
            self.lbl_pos.setText(f"Clicked at (x:{pic_point.x()}, y:{pic_point.y()})")

    def wheelEvent(self, event):
        """处理鼠标滚轮事件，调整图像的缩放比例"""
        # 获取当前的 zoom_factor，默认为 1.0

        if event.angleDelta().y() > 0:
            self.zoom_factor = 1.5  # 放大
        else:
            self.zoom_factor = 0.9  # 缩小

        # 更新图像的缩放
        self.set_image(self.zoom_factor)

    def draw_line_between_points(self, point1, point2):
        """绘制两点之间的连线"""
        if self.img is not None:
            # 绘制红色连线，BGR格式
            cv2.line(self.img, (point1.x(), point1.y()), (point2.x(), point2.y()), (0, 0, 255), 2)

            # 将更新后的图像转换为 QImage 格式
            height, width, channel = self.img.shape
            bytes_per_line = 3 * width
            q_image = QImage(self.img.data, width, height, bytes_per_line, QImage.Format_BGR888)
            pixmap = QPixmap.fromImage(q_image)
            pixmap = pixmap.scaled(self.lbl_pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)

            # 更新 QLabel 显示图像
            self.lbl_pic.setPixmap(pixmap)

    def draw_red_dot(self, point):
        """绘制红点并显示坐标"""
        if self.img is not None and self.click_pos is not None:
            # 在图像上绘制红点
            cv2.circle(self.img, (point.x(), point.y()), 5, (255, 0, 0), -1)  # 绘制红点，BGR格式

            # 在图像上绘制坐标
            text = f"({point.x()}, {point.y()})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(self.img, text, (point.x() + 10, point.y() - 10), font, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            # 将更新后的图像转换为 QImage 格式
            height, width, channel = self.img.shape
            bytes_per_line = 3 * width
            q_image = QImage(self.img.data, width, height, bytes_per_line, QImage.Format_BGR888)
            pixmap = QPixmap.fromImage(q_image)
            pixmap = pixmap.scaled(self.lbl_pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)

            # 更新 QLabel 显示图像
            self.lbl_pic.setPixmap(pixmap)


class MainWindow(QMainWindow):
    def __init__(self, txt_file_path, video_file_path, output_file_npy):
        super().__init__()

        # 设置主窗口标题
        self.setWindowTitle("主窗口")

        # 创建 Widget 实例，并设置为主窗口的中心控件
        self.widget = Widget(txt_file_path, video_file_path, output_file_npy)
        self.setCentralWidget(self.widget)

        # 连接 Widget 的退出信号到 MainWindow 的 exit_application 方法
        self.widget.exit_signal.connect(self.exit_application)



    def exit_application(self, value1, value2):
        print(f"MainWindow received: {value1}, {value2}")  # 这里可以存储或处理这些值



        self.close()  # 关闭 MainWindow


class AppLauncher:
    def __init__(self, txt_file_path, video_file_path, output_file_npy):
        self.txt_file_path = txt_file_path
        self.video_file_path = video_file_path
        self.output_file_npy = output_file_npy

    def run(self):
        app = QApplication(sys.argv)
        main_window = MainWindow(self.txt_file_path, self.video_file_path, self.output_file_npy)
        main_window.resize(1920, 1080)
        main_window.show()
        # sys.exit(app.exec_())
        app.exec_()



# if __name__ == "__main__":
#     # 需要传递的文件路径
#     txt_file_path = '/home/lubohan/RVFusion/server/data/mydata/20250110_01/video_20250110_130106_scene02.txt'
#     video_file_path = '/home/lubohan/RVFusion/server/data/mydata/20250110_01/video_20250110_130106_scene02.avi'
#     output_file_npy = '/home/lubohan/RVFusion/server/manualAnnotate/cloest_img_point_withlaneid.npy'

#     # 创建并运行应用
#     app_launcher = AppLauncher(txt_file_path, video_file_path, output_file_npy)
#     app_launcher.run()
    
#     print('1111')