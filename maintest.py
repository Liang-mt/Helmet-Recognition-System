import cv2
import time
import threading
from detect_plate import load_model,detect_Recognition_plate,draw_result,get_second
from detect_test import detect_carhat,draw_carhat
from tools import detectdraw
from plate_recognition.plate_rec import allFilePath,init_model,cv_imread
import torch
import time
import cv2
import os
import numpy as np

# 全局变量
capture = None  # 摄像头捕获对象
screenshot_interval = 5  # 抓拍的时间间隔，单位为秒


def init_camera():
    global capture
    capture = cv2.VideoCapture("./video/1.mp4")  # 打开序号为 1 的摄像头


def capture_frame():
    global capture
    if capture is not None:
        ret, frame = capture.read()  # 读取摄像头帧
        if ret:
            return frame
    return None


def save_screenshot(frame):
    # 获取当前时间
    current_time = time.strftime('%Y%m%d%H%M%S', time.localtime(time.time()))

    # 保存截图
    image_name = "./save_result/" + current_time + ".jpg"
    cv2.imwrite(image_name, frame)
    print('已进行抓拍，保存截图:', image_name)

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detect_model = './weights/plate_detect.pt'
    rec_model = './weights/plate_rec_color.pth'
    detect_carhat_model = './weights/best_yolov5s.pt'
    is_color = False

    detect_model = load_model(detect_model, device)  # 初始化车牌检测模型
    detect_carhat_model = load_model(detect_carhat_model, device)  # 初始化整车检测模型
    plate_rec_model = init_model(device, rec_model, is_color=is_color)  # 初始化车牌识别模型

    img_size = 640

    # 初始化摄像头
    init_camera()

    # 获取当前时间
    start_time = time.time()

    # 调用摄像头进行实时检测和抓拍
    while True:
        ret, frame = capture.read()  # 读取摄像头帧

        if not ret:  # 读取摄像头帧失败时退出循环
            break

        current_time = time.time()

        dict_list = detect_Recognition_plate(detect_model, frame, device, plate_rec_model, img_size,
                                             is_color=is_color)  # 检测以及识别车牌
        dict_carhat_list = detect_carhat(detect_carhat_model, frame, device, img_size)


        if current_time - start_time >= screenshot_interval:
            for detection in dict_carhat_list:
                detectdraw(dict_list, frame, detection)
                start_time = current_time  # 更新开始时间

        ori_img = draw_carhat(frame, dict_carhat_list)
        ori_img = draw_result(ori_img, dict_list)  # 绘制检测结果

        cv2.imshow("Real-time Detection", ori_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # 按下 'q' 键退出程序
            break

    # 释放摄像头和窗口
    capture.release()
    cv2.destroyAllWindows()