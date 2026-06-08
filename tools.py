import cv2
import time
import numpy as np
import os
import json
import re


class HelmetPlateSystem:
    def __init__(self, ser=None, save_dir="./save_result", confirm_frames=3,
                 similarity_threshold=0.8, timeout_sec=2.0,
                 enable_persist=False, persist_file="./carplate_db.json",
                 auto_save_interval=30):
        """
        ser: 串口对象，传入 0 或 None 表示不启用串口发送
        enable_persist: 是否开启持久化（True/False）
        persist_file: 持久化文件路径（仅 enable_persist=True 时生效）
        auto_save_interval: 自动保存间隔（秒）
        """
        # ser=0 视为不启用串口
        self.ser = ser if ser not in (0, None) else None
        self.save_dir = save_dir
        self.confirm_frames = confirm_frames
        self.similarity_threshold = similarity_threshold
        self.timeout_sec = timeout_sec
        self.enable_persist = enable_persist
        self.persist_file = persist_file
        self.auto_save_interval = auto_save_interval

        # 状态
        self.carplate = []
        self.carhatsrc = []
        self.previous_plate = None
        self.confirm_count = 0
        self.last_seen_time = time.time()
        self.last_persist_time = 0

        os.makedirs(self.save_dir, exist_ok=True)

        # 仅当开启持久化时才加载历史数据
        if self.enable_persist:
            self._load_from_disk()

    def _load_from_disk(self):
        """从本地文件加载已记录的车牌"""
        if not os.path.exists(self.persist_file):
            return

        try:
            with open(self.persist_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.carplate = data.get('carplate', [])
                print(f"[持久化] 已加载 {len(self.carplate)} 条历史记录: {self.carplate}")
        except Exception as e:
            print(f"[警告] 持久化文件加载失败: {e}")

    def _save_to_disk(self, force=False):
        """保存车牌列表到本地文件"""
        if not self.enable_persist:
            return

        current_time = time.time()
        if not force and (current_time - self.last_persist_time) < self.auto_save_interval:
            return

        try:
            with open(self.persist_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'carplate': self.carplate,
                    'last_update': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                }, f, ensure_ascii=False, indent=2)
            self.last_persist_time = current_time
            print(f"[持久化] 已保存 {len(self.carplate)} 条记录到 {self.persist_file}")
        except Exception as e:
            print(f"[警告] 持久化文件保存失败: {e}")

    def clear_persist(self):
        """清空持久化数据"""
        self.carplate = []
        self.carhatsrc = []
        if self.enable_persist and self.persist_file and os.path.exists(self.persist_file):
            try:
                os.remove(self.persist_file)
                print("[持久化] 本地数据已清空")
            except Exception as e:
                print(f"[警告] 清空持久化文件失败: {e}")

    def _safe_crop(self, frame, rect):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, rect)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    def _send_serial(self, data):
        """串口发送，ser=0 或 None 时跳过"""
        if self.ser is None:
            return

        try:
            self.ser.write(data.encode('utf-8'))
            print(f"[串口] 已发送: {data}")
        except Exception as e:
            print(f"[警告] 串口发送失败: {e}")

    def _save_image(self, img, plate):
        # 格式：年-月-日-时-分-秒-车牌号.jpg
        timestamp = time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime())

        # 清理非法文件名字符（保留中文）
        safe_plate = re.sub(r'[\\/:*?"<>|]', '', plate)

        filename = os.path.join(self.save_dir, f"{timestamp}-{safe_plate}.jpg")
        # 转为绝对路径，统一使用正斜杠
        abs_path = os.path.abspath(filename).replace('\\', '/')

        try:
            # cv2.imwrite 不支持中文路径，改用 imencode + Python 原生写入
            _, buffer = cv2.imencode('.jpg', img)
            with open(filename, 'wb') as f:
                f.write(buffer)
            return abs_path
        except Exception as e:
            print(f"[警告] 图像保存失败: {e}")
            return None

    def compute_similarity(self, image1, image2):
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
        template = cv2.resize(gray1, (gray2.shape[1], gray2.shape[0]))
        res = cv2.matchTemplate(template, gray2, cv2.TM_CCOEFF_NORMED)
        return np.max(res)

    def is_duplicate_screenshot(self, screenshot):
        for saved in self.carhatsrc:
            if self.compute_similarity(screenshot, saved) > self.similarity_threshold:
                return True
        return False

    def check_rectangle_overlap(self, rect1, rect2):
        return not (
            rect1[2] < rect2[0] or rect1[0] > rect2[2] or
            rect1[3] < rect2[1] or rect1[1] > rect2[3]
        )

    def _commit(self, plate, img):
        if self.is_duplicate_screenshot(img):
            print(f"[去重] 图像与已存记录相似度过高，跳过")
            return

        self.carplate.append(plate)
        self.carhatsrc.append(img)

        print(f"[入库] 车牌 {plate} 已确认")
        print(f"[列表] 当前已记录: {self.carplate}")

        self._send_serial(plate)
        saved_path = self._save_image(img, plate)
        if saved_path:
            print(f"[保存] 图像已保存至 {saved_path}")

        # 仅开启持久化时才触发保存
        self._save_to_disk(force=True)

    def picdraw(self, frame, detection, detection2):
        input_plate = detection2.get('plate_no')
        if not input_plate:
            return

        if input_plate in self.carplate:
            return

        point = detection['rect']
        newimg = self._safe_crop(frame, point)
        if newimg is None:
            return

        current_time = time.time()

        if (input_plate != self.previous_plate and
                (current_time - self.last_seen_time) > self.timeout_sec):
            self.confirm_count = 0

        self.last_seen_time = current_time

        if input_plate == self.previous_plate:
            self.confirm_count += 1
            if self.confirm_count >= self.confirm_frames:
                self._commit(input_plate, newimg)
                self.confirm_count = 0
        else:
            self.previous_plate = input_plate
            self.confirm_count = 1

        self._save_to_disk()

    def detectdraw(self, result2, frame, detection):
        cls = detection['class']
        point = detection['rect']
        if cls == 0:
            for detection2 in result2:
                if self.check_rectangle_overlap(detection2['rect'], point):
                    self.picdraw(frame, detection, detection2)
                    break