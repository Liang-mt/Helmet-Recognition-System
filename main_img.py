# -*- coding: UTF-8 -*-
from detect_plate import load_model,detect_Recognition_plate,draw_result,get_second
from detect_test import detect_carhat,draw_carhat
from tools import HelmetPlateSystem
from plate_recognition.plate_rec import allFilePath,init_model,cv_imread
import copy
import argparse
import torch
import time
import cv2
import os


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

    # 读取图片
    image_path = './imgs/23.png'
    frame = cv2.imread(image_path)

    # 进行车牌检测和识别
    dict_list = detect_Recognition_plate(detect_model, frame, device, plate_rec_model, img_size,is_color=is_color)  # 检测以及识别车牌
    dict_carhat_list = detect_carhat(detect_carhat_model, frame, device, img_size)

    for detection in dict_carhat_list:
        system.detectdraw(dict_list, frame, detection)

    ori_img = draw_result(frame, dict_list)  # 绘制检测结果
    ori_img = draw_carhat(ori_img, dict_carhat_list)

    # 显示结果
    cv2.imshow("Detection Result", ori_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()