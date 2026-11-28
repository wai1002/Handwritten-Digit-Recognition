# -*- coding: utf-8 -*-
# 应该在界面启动的时候就将模型加载出来，设置tmp的目录来放中间的处理结果
import shutil
from collections import Counter
from time import sleep
import cv2
import numpy as np
import paddleocr
import torch
import torch.nn.functional as F
from ctpn_model import CTPN_Model
from ctpn_utils import gen_anchor, bbox_transfor_inv, clip_box, filter_bbox, nms, TextProposalConnectorOriented
from ctpn_utils import resize
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import threading
import config
from PIL import Image
import os
import sys
from pathlib import Path
import cv2
import torch
import torch.backends.cudnn as cudnn
import os.path as osp

from images.UI.main_ui import Ui_MainWindow
from images.UI import img

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  #
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ocr = paddleocr.PaddleOCR(use_angle_cls=True, show_log=False)
weights = os.path.join(config.checkpoints_dir, 'CTPN.pth')
model = CTPN_Model()
model.load_state_dict(torch.load(weights, map_location=device)['model_state_dict'])
model.to(device)
model.eval()


# 添加一个关于界面
# 窗口主类
def get_det_boxes(image, display=True):
    cachetxt = []
    txtresult = ocr.ocr(image, cls=True, det=True)[0]
    image_c = image.copy()
    image = resize(image, height=720)
    h, w = image.shape[:2]
    image = image.astype(np.float32) - config.IMAGE_MEAN
    image = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()

    # img = cv2.imread("test1.jpg")

    with torch.no_grad():
        image = image.to(device)
        cls, regr = model(image)

        cls_prob = F.softmax(cls, dim=-1).cpu().numpy()
        regr = regr.cpu().numpy()
        anchor = gen_anchor((int(h / 16), int(w / 16)), 16)
        bbox = bbox_transfor_inv(anchor, regr)
        bbox = clip_box(bbox, [h, w])
        # print(bbox.shape)

        fg = np.where(cls_prob[0, :, 1] > 0.5)[0]
        # print(np.max(cls_prob[0, :, 1]))
        select_anchor = bbox[fg, :]
        select_score = cls_prob[0, fg, 1]
        select_anchor = select_anchor.astype(np.int32)
        # print(select_anchor.shape)
        keep_index = filter_bbox(select_anchor, 16)

        # nms
        select_anchor = select_anchor[keep_index]
        select_score = select_score[keep_index]
        select_score = np.reshape(select_score, (select_score.shape[0], 1))
        nmsbox = np.hstack((select_anchor, select_score))
        keep = nms(nmsbox, 0.3)

        # print(keep)
        select_anchor = select_anchor[keep]
        select_score = select_score[keep]

        # text line-
        textConn = TextProposalConnectorOriented()
        text = textConn.get_text_lines(select_anchor, select_score, [h, w])
        if txtresult:
            for i in range(len(txtresult)):
                txt = str(txtresult[i][1])
                xyxy = txtresult[i][0]

                x1, y1 = xyxy[3], xyxy[1]
                output_txt = txt.split("'")[1]
                cachetxt.append(output_txt)

                if display:
                    cv2.rectangle(image_c, (int(x1[0]), int(x1[1])), (int(y1[0]), int(y1[1])), (0, 0, 255), 2)
                    cv2.putText(image_c, output_txt, (int(x1[0]) * 2, int(y1[1] + 200)), cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (255, 0, 0),
                                2,
                                cv2.LINE_AA)
        else:
            image_c = image_c

        return text, image_c, cachetxt


class MainWindow(QMainWindow, Ui_MainWindow):
    draw_img_on_window_signal = QtCore.pyqtSignal(np.ndarray, QWidget)



        # 基本配置不动，然后只动第三个界面
    def __init__(self):
        # 初始化界面
        super().__init__()
        self.setupUi(self)  # 加载UI设置
        self.setWindowIcon(QIcon("images/UI/young.png"))
        self.selected_index = 0
        # 图片读取进程
        self.output_size = 570
        self.img2predict = ""
        self.device = 'cuda'
        # # 初始化视频读取线程
        self.vid_source = 0  # 初始设置为摄像头
        self.stopEvent = threading.Event()
        self.webcam = True
        self.stopEvent.clear()
        self.timer = QTime()
        self.timer_file = QTime()
        self.btn_fun()
        self.maxnum = 0

    def btn_fun(self):
        self.comboBox_2.currentIndexChanged.connect(self.on_combobox_changed)
        self.pushButton.clicked.connect(self.btn_up_img)
        self.pushButton_2.clicked.connect(self.stop_detection)
        self.pushButton_3.clicked.connect(self.start_detection)

    def on_combobox_changed(self):
        self.selected_index = self.comboBox_2.currentIndex()

    def start_detection(self):
        if self.selected_index == 0:
            self.detect_img()
        if self.selected_index == 1:
            self.init_timer_file()
            self.detect_vid()
        if self.selected_index == 2:
            self.init_timer_file()
            self.detect_vid()

    def stop_detection(self):
        # 清除显示的图片
        empty_pixmap = QPixmap()  # 创建一个空的QPixmap对象
        self.maxnum = 0
        if self.selected_index == 0:
            # 将空的QPixmap对象设置给self.label_3
            self.label_16.setPixmap(empty_pixmap)
            self.label_17.setText(" ")


        elif self.selected_index == 1:
            self.cap.release()
            self.timer_file.stop()
            self.label_16.setPixmap(empty_pixmap)
            self.label_17.setText(" ")

        elif self.selected_index == 2:
            self.cap.release()
            self.timer.stop()
            self.label_16.setPixmap(empty_pixmap)
            self.label_17.setText(" ")

    '''
    ***模型初始化***
    '''

    def show_info(self, info):
        try:
            for key, value in info.items():
                print(key, value)
                if key in self.label_dict:
                    label = self.label_dict[key]
                    label.setText(str(value))
        except Exception as e:
            print(e)

    '''
    ***上传图片***
    '''

    def upload_img(self):
        # 选择录像文件进行读取
        try:
            self.fileName, _ = QFileDialog.getOpenFileName(self, 'Choose file', '', '*.jpg *.png *.tif *.jpeg')
            suffix = self.fileName.split(".")[-1]
            save_path = osp.join("images/tmp", "tmp_upload." + suffix)
            shutil.copy(self.fileName, save_path)
            # 应该调整一下图片的大小，然后统一防在一起
            im0 = cv2.imread(save_path)
            resize_scale = self.output_size / im0.shape[0]
            im0 = cv2.resize(im0, (0, 0), fx=resize_scale, fy=resize_scale)
            cv2.imwrite("images/tmp/upload_show_result.jpg", im0)
            self.img2predict = self.fileName
            self.display_max_image("images/tmp/upload_show_result.jpg")


        except OSError as reason:
            print('文件打开出错啊！核对路径是否正确' + str(reason))
        else:
            # 判断图片是否为空
            if not self.fileName:
                QtWidgets.QMessageBox.warning(self, u"Warning", u"打开图片失败", buttons=QtWidgets.QMessageBox.Ok,
                                              defaultButton=QtWidgets.QMessageBox.Ok)

    def btn_up_img(self):
        if self.selected_index == 0:
            self.upload_img()
        if self.selected_index == 1:
            self.open_mp4()
        if self.selected_index == 2:
            self.init_timer()
            self.cap = cv2.VideoCapture(0)
            self.display_video()

    def display_max_image(self, image_path):
        label_size = self.label_16.size()  # 获取 QLabel 的大小
        label_width = label_size.width()
        label_height = label_size.height()

        pixmap = QPixmap(image_path)

        # 计算图像需要缩放的比例
        width_ratio = label_width / pixmap.width()
        height_ratio = label_height / pixmap.height()
        scale_factor = min(width_ratio, height_ratio)

        # 缩放图像
        scaled_width = int(pixmap.width() * scale_factor)
        scaled_height = int(pixmap.height() * scale_factor)
        scaled_pixmap = pixmap.scaled(scaled_width, scaled_height, Qt.KeepAspectRatio)

        self.label_16.setPixmap(scaled_pixmap)





    '''
    ***检测图片***
    '''

    def detect_img(self):
        outtext = ""
        output_size = self.output_size
        source = self.img2predict  # file/dir/URL/glob, 0 for webcam
        if source == "":
            QMessageBox.warning(self, "请上传", "请先上传图片再进行检测")
        else:
            source = str(source)
            image = cv2.imread(source)
            orig_imgdata = image
            _, image, labeltxt = get_det_boxes(image)
            resize_scale = output_size / orig_imgdata[0].shape[0]
            im0 = cv2.resize(image, (0, 0), fx=resize_scale, fy=resize_scale)
            cv2.imwrite("images/tmp/single_result.jpg", im0)
            self.display_max_image(QPixmap('images/tmp/single_result.jpg'))
            for item in labeltxt:
                outtext += (item + "\n")
            self.label_17.setText(str(outtext))
            print(str(outtext))

            # print(labeltxt)
            # self.label_17.setText(str(labeltxt))

            # self.label_18.setText(str(hatflag))
            # self.label_minnum.setText(str(nohatflag))

    '''
    ### 界面关闭事件 ### 
    '''

    def closeEvent(self, event):
        reply = QMessageBox.question(self,
                                     '退出',
                                     "你确定要退出系统吗？",
                                     QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.close()
            event.accept()
        else:
            event.ignore()

    '''
    ### 视频关闭事件 ### 
    '''

    def init_timer(self):
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.display_video)

    def init_timer_file(self):
        self.timer_file = QTimer(self)
        self.timer_file.timeout.connect(self.detect_vid)

    def display_video(self):
        self.label_16.setEnabled(True)
        self.timer.start()
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            img = QImage(frame.data, frame.shape[1], frame.shape[0], QImage.Format_RGB888)
            self.label_16.setPixmap(QPixmap.fromImage(img))

    '''
    ### 开启视频文件检测事件 ### 
    '''

    def open_mp4(self):
        fileName, fileType = QFileDialog.getOpenFileName(self, '选择文件', '', '*.mp4 *.avi')
        if fileName:
            self.fileName = fileName
            self.cap = cv2.VideoCapture(fileName)
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (640, 480))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = QImage(frame.data, frame.shape[1], frame.shape[0], QImage.Format_RGB888)
                self.label_16.setPixmap(QPixmap.fromImage(img))

    '''
    ### 视频开启事件 ### 
    '''

    def detect_vid(self):
        self.timer_file.start()
        outtext = ""
        ret, frame = self.cap.read()
        if ret:
            _, image, labeltxt = get_det_boxes(frame)
            # self.label_18.setText(str(hatflag))
            # self.label_minnum.setText(str(nohatflag))
            frame = cv2.resize(image, (640, 480))

            img = QImage(frame.data, frame.shape[1], frame.shape[0], QImage.Format_BGR888)

            frame = img.scaled(self.label_16.size(), Qt.AspectRatioMode.KeepAspectRatio)

            self.label_16.setPixmap(QPixmap.fromImage(frame))
            for item in labeltxt:
                outtext += (item + "\n")
            self.label_17.setText(str(labeltxt))
            print(str(outtext))

        else:
            self.timer_file.stop()
            self.cap.release()

    # 视频和摄像头的主函数是一样的，不过是传入的source不同罢了

    '''
    ### 界面重置事件 ### 
    '''

    def reset_vid(self):
        self.vid_source = '0'
        self.webcam = True

    '''
    ### 视频重置事件 ### 
    '''




if __name__ == "__main__":
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())
