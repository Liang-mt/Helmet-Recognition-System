# -*- coding: UTF-8 -*-

import warnings
# 只屏蔽 torch.meshgrid 的警告
warnings.filterwarnings('ignore', message='.*torch.meshgrid.*', category=UserWarning)
# 禁止特定的警告输出
warnings.filterwarnings("ignore", message="Fusing layers...")

from detect_plate import load_model,detect_Recognition_plate,draw_result,get_second
from detect_test import detect_carhat,draw_carhat
from tools import HelmetPlateSystem
from plate_recognition.plate_rec import allFilePath,init_model,cv_imread
import torch
import time
import cv2
import os
import numpy as np
import serial

#ser = serial.Serial("COM3", 9600) # arduino UNO  端串口号  打开COMXX，将波特率配置为9600，其余参数使用默认值  注意这里一定要看自己插入的串口是哪个
ser = 0
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detect_model = './weights/plate_detect.pt'
    rec_model = './weights/plate_rec_color.pth'
    detect_carhat_model = './weights/best_yolov5s.pt'
    is_color = False

    system = HelmetPlateSystem(
        ser=ser,  # 串口对象
        save_dir="./save_result",  # 保存路径
        confirm_frames=3,  # 连续 3 帧确认（可根据需求调整）
        similarity_threshold=0.8,  # 图像相似度阈值
        timeout_sec=2.0,  # 2 秒未识别到同一车牌则重置计数
        enable_persist = False  # ← 关闭持久化
    )


    detect_model = load_model(detect_model, device)  # 初始化车牌检测模型
    detect_carhat_model = load_model(detect_carhat_model, device)  # 初始化整车检测模型
    plate_rec_model = init_model(device, rec_model, is_color=is_color)  # 初始化车牌识别模型

    img_size = 640

    cap = cv2.VideoCapture("1.mp4")  # 打开视频文件
    #cap.set(cv2.CAP_PROP_EXPOSURE, -7)
    # video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # fps = cap.get(cv2.CAP_PROP_FPS)
    #
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    # out = cv2.VideoWriter('./video/video_output6.avi', fourcc, fps, (video_width, video_height))

    while True:
        ret, frame = cap.read()  # 从视频文件读取帧

        if not ret:  # 读取视频帧失败时退出循环
            break

        dict_list = detect_Recognition_plate(detect_model, frame, device, plate_rec_model, img_size,
                                             is_color=is_color)  # 检测以及识别车牌
        dict_carhat_list = detect_carhat(detect_carhat_model, frame, device, img_size)#对未佩戴头盔人员的检测

        for detection in dict_carhat_list:
            system.detectdraw(dict_list, frame, detection)

        ori_img = draw_carhat(frame, dict_carhat_list)
        ori_img = draw_result(ori_img, dict_list)  # 绘制检测结果

        #out.write(ori_img)  # 将帧写入输出视频文件

        #cv2.imshow("Real-time Detection", ori_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # 按下 'q' 键退出程序
            break

    cap.release()  # 释放视频文件
    #out.release()  # 关闭输出视频文件
    cv2.destroyAllWindows()