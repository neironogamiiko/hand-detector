import cv2 as cv
import Hand_Tracking_Module as ht
import time; import math

def calculate_angle(a, b, c):
    # Обчислює кут ABC між трьома точками
    # a, b, c — координати точок (x, y)
    ax, ay = a
    bx, by = b
    cx, cy = c

    # Вектори AB і CB, де B - вершина кута
    ab = (ax - bx, ay - by)
    cb = (cx - bx, cy - by)

    dot_product = ab[0] * cb[0] + ab[1] * cb[1] # Скалярний добуток векторів

    # Довжини векторів
    ab_len = math.hypot(*ab)
    cb_len = math.hypot(*cb)

    if ab_len * cb_len == 0:
        return 0 # уникаємо ділення на нуль, якщо вектор нульової довжини

    value = dot_product / (ab_len * cb_len) # Обчислюємо косинус кута між векторами
    value = max(-1.0, min(1.0, value))  # Захист від помилок округлення, щоб не вийшло за межі [-1,1]
    angle = math.degrees(math.acos(value)) # Обчислюємо кут у градусах
    return angle

previous_time = 0

width_camera = 1000; height_camera = 480
camera = cv.VideoCapture(1)
camera.set(3, width_camera); camera.set(4, height_camera)

detector = ht.HandDetector()

while True:
    ret, frame = camera.read()
    frame = detector.find_hands(frame=frame,draw_flag=True)

    if detector.hand_key_points:
        for hand_num in range(len(detector.hand_key_points)):
            landmarks, hand_label = detector.find_position(frame=frame, hand_number=hand_num)
            if not landmarks:
                continue

            fingers = []

            # ==== Великий палець через кут ====
            thumb_angle = calculate_angle(
                (landmarks[2][1], landmarks[2][2]), # Точка 2 - суглоб біля основи великого пальця
                (landmarks[3][1], landmarks[3][2]), # Точка 3 - середній суглоб великого пальця
                (landmarks[4][1], landmarks[4][2])  # Точка 4 - кінчик великого пальця
            )
            fingers.append(1 if thumb_angle > 160 else 0)  # 160° ~ розігнутий

            # ==== Інші пальці через відстань ====
            finger_tips = [8, 12, 16, 20]
            finger_pips = [6, 10, 14, 18]

            for tip, pip in zip(finger_tips, finger_pips):
                dist_tip = math.hypot(landmarks[tip][1] - landmarks[0][1], landmarks[tip][2] - landmarks[0][2])
                dist_pip = math.hypot(landmarks[pip][1] - landmarks[0][1], landmarks[pip][2] - landmarks[0][2])
                fingers.append(1 if dist_tip > dist_pip else 0)

            total_fingers = fingers.count(1)

            # Виводимо над зап’ястям
            x_text = landmarks[0][1] - 50
            y_text = landmarks[0][2] - 20
            cv.putText(frame, f'{hand_label}: {total_fingers}', (x_text, y_text),
                       cv.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)

    # ==== FPS ====
    current_time = time.time()
    fps = 1 / (current_time - previous_time)
    previous_time = current_time

    cv.putText(frame, f'FPS:{str(int(fps))}', (5, 30),
               cv.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 255), 2)

    cv.imshow("Camera", frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        camera.release(); cv.destroyAllWindows()
        break
