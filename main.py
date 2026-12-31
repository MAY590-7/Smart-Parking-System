
import cv2
import easyocr
import numpy as np
import re
import os
import json
import math
from datetime import datetime

# =====================================
# 1. 系統設定
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "parking_data.json")

RATE_PER_HOUR = 30

# 車牌格式：四位數字 + 兩至三位英文
PLATE_PATTERN = r"\d{4}[A-Z]{2,3}"

print("================================")
print("      智慧停車場管理系統")
print("================================")

# =====================================
# 2. 建立 OCR 辨識器
# =====================================

print("正在載入 EasyOCR...")

reader = easyocr.Reader(['en'])

print("OCR 載入完成！")


# =====================================
# 3. 建立及讀取資料庫
# =====================================

def load_data():

    if not os.path.exists(DATA_FILE):
        return {
            "active": {},
            "history": []
        }

    try:
        with open(DATA_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("資料格式錯誤")

        data.setdefault("active", {})
        data.setdefault("history", [])

        return data

    except (json.JSONDecodeError, ValueError):
        print("資料檔案格式錯誤，請檢查 parking_data.json")
        return {
            "active": {},
            "history": []
        }


parking_data = load_data()


def save_data():

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            parking_data,
            file,
            ensure_ascii=False,
            indent=4
        )


# =====================================
# 4. 車牌辨識功能
# =====================================

def recognize_plate(image_name):

    image_path = os.path.join(BASE_DIR, image_name)

    print("\n正在讀取圖片：", image_name)

    img = cv2.imread(image_path)

    if img is None:
        print("圖片讀取失敗！")
        print("圖片路徑：", image_path)
        return None

    # OpenCV 灰階處理
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    print("圖片讀取成功！")

    # EasyOCR 辨識
    results = reader.readtext(
        img,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
        detail=1
    )

    if not results:
        print("沒有辨識到文字！")
        return None

    print("\nOCR 辨識結果：")

    candidates = []

    for item in results:

        text = item[1]
        confidence = item[2]

        print("辨識文字：", text)
        print("信心分數：", round(confidence, 2))

        # 清除非英文字母及數字
        plate = re.sub(
            r"[^A-Z0-9]",
            "",
            text.upper()
        )

        if confidence >= 0.35:

            if re.fullmatch(PLATE_PATTERN, plate):

                candidates.append(
                    (plate, confidence, item[0])
                )

    # 如果 OCR 把車牌拆成數字及英文，
    # 嘗試將同一水平位置的文字合併
    if not candidates:

        rows = []

        for item in results:

            text = re.sub(
                r"[^A-Z0-9]",
                "",
                item[1].upper()
            )

            confidence = item[2]

            if not text or confidence < 0.35:
                continue

            box = item[0]

            center_y = sum(point[1] for point in box) / 4
            center_x = sum(point[0] for point in box) / 4

            placed = False

            for row in rows:

                if abs(row["y"] - center_y) < 40:

                    row["items"].append(
                        (center_x, text, confidence)
                    )

                    placed = True
                    break

            if not placed:

                rows.append({
                    "y": center_y,
                    "items": [(center_x, text, confidence)]
                })

        for row in rows:

            ordered = sorted(
                row["items"],
                key=lambda x: x[0]
            )

            combined = "".join(
                item[1] for item in ordered
            )

            if re.fullmatch(PLATE_PATTERN, combined):

                confidence = sum(
                    item[2] for item in ordered
                ) / len(ordered)

                candidates.append(
                    (combined, confidence, None)
                )

    if not candidates:

        print("沒有辨識到符合格式的車牌！")
        return None

    # 選擇信心分數最高的結果
    candidates.sort(
        key=lambda x: x[1],
        reverse=True
    )

    plate_number = candidates[0][0]

    print("\n車牌辨識成功：", plate_number)

    return plate_number


# =====================================
# 5. 車輛入場功能
# =====================================

def vehicle_entry():

    print("\n========== 車輛入場 ==========")

    plate = recognize_plate("car_in.jpg")

    if plate is None:
        print("入場失敗：車牌辨識失敗！")
        return

    # 檢查是否已經在場
    if plate in parking_data["active"]:

        print("\n拒絕入場！")
        print("這台車已經在停車場內。")
        print("車牌號碼：", plate)

        print(
            "原本進場時間：",
            parking_data["active"][plate]["entry_time"]
        )

        return

    # 記錄進場時間
    entry_time = datetime.now()

    parking_data["active"][plate] = {
        "entry_time": entry_time.isoformat(
            timespec="seconds"
        )
    }

    save_data()

    print("\n車輛入場成功！")
    print("車牌號碼：", plate)

    print(
        "進場時間：",
        entry_time.strftime("%Y-%m-%d %H:%M:%S")
    )

    print("已開始計時！")


# =====================================
# 6. 車輛出場功能
# =====================================

def vehicle_exit():

    print("\n========== 車輛出場 ==========")

    plate = recognize_plate("car_out.jpg")

    if plate is None:
        print("出場失敗：車牌辨識失敗！")
        return

    print("出場車牌：", plate)

    # 檢查是否有進場紀錄
    if plate not in parking_data["active"]:

        print("\n拒絕出場結算！")
        print("這台車沒有進場紀錄。")

        return

    # 取得進場時間
    entry_info = parking_data["active"][plate]

    entry_time = datetime.fromisoformat(
        entry_info["entry_time"]
    )

    # 記錄出場時間
    exit_time = datetime.now()

    # 計算停車秒數
    elapsed_seconds = max(
        0,
        int((exit_time - entry_time).total_seconds())
    )

    # 計算停車分鐘
    parking_minutes = math.ceil(
        elapsed_seconds / 60
    )

    # 每小時 30 元，不足一元進位
    fee = math.ceil(
        parking_minutes * RATE_PER_HOUR / 60
    )

    # 計算時分秒
    hours = elapsed_seconds // 3600

    minutes = (elapsed_seconds % 3600) // 60

    seconds = elapsed_seconds % 60

    parking_time = (
        f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    )

    # =================================
    # 7. 顯示結算資料
    # =================================

    print("\n========== 停車費用結算 ==========")

    print("車牌號碼：", plate)

    print(
        "進場時間：",
        entry_time.strftime("%Y-%m-%d %H:%M:%S")
    )

    print(
        "出場時間：",
        exit_time.strftime("%Y-%m-%d %H:%M:%S")
    )

    print("停車時間：", parking_time)

    print("停車分鐘：", parking_minutes)

    print("收費標準：", RATE_PER_HOUR, "元 / 小時")

    print("應繳費用：", fee, "元")

    print("==================================")

    # =================================
    # 8. 儲存歷史紀錄
    # =================================

    record = {
        "plate": plate,
        "entry_time": entry_time.isoformat(
            timespec="seconds"
        ),
        "exit_time": exit_time.isoformat(
            timespec="seconds"
        ),
        "parking_seconds": elapsed_seconds,
        "parking_time": parking_time,
        "fee": fee
    }

    parking_data["history"].append(record)

    # 移除目前在場紀錄
    del parking_data["active"][plate]

    save_data()

    print("\n車輛出場成功！")
    print("停車紀錄已保存。")


# =====================================
# 9. 查詢目前在場車輛
# =====================================

def show_active_vehicles():

    print("\n========== 目前在場車輛 ==========")

    active = parking_data["active"]

    if not active:

        print("目前沒有車輛在停車場內。")
        return

    for plate, info in active.items():

        entry_time = datetime.fromisoformat(
            info["entry_time"]
        )

        elapsed = max(
            0,
            int((datetime.now() - entry_time).total_seconds())
        )

        print("\n車牌：", plate)

        print(
            "進場時間：",
            entry_time.strftime("%Y-%m-%d %H:%M:%S")
        )

        print("已停車：", elapsed // 60, "分鐘")


# =====================================
# 10. 查詢歷史紀錄
# =====================================

def show_history():

    print("\n========== 歷史停車紀錄 ==========")

    history = parking_data["history"]

    if not history:

        print("目前沒有歷史紀錄。")
        return

    for record in history:

        print("\n車牌：", record["plate"])

        print("進場：", record["entry_time"])

        print("出場：", record["exit_time"])

        print("停車時間：", record["parking_time"])

        print("費用：", record["fee"], "元")


# =====================================
# 11. 主選單
# =====================================

while True:

    print("\n")
    print("================================")
    print("       智慧停車場管理系統")
    print("================================")

    print("1. 車輛進場")
    print("2. 車輛出場")
    print("3. 查詢目前在場車輛")
    print("4. 查詢歷史停車紀錄")
    print("5. 離開系統")

    print("================================")

    choice = input("請選擇功能：").strip()

    if choice == "1":

        vehicle_entry()

    elif choice == "2":

        vehicle_exit()

    elif choice == "3":

        show_active_vehicles()

    elif choice == "4":

        show_history()

    elif choice == "5":

        print("\n停車場系統已關閉！")
        break

    else:

        print("輸入錯誤，請重新選擇！")
