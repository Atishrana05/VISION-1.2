"""Optional low-resource webcam gestures for ADRAXO (Windows-first)."""
import os
import threading
import time

_started = False

def _worker():
    try:
        import cv2
        import mediapipe as mp
        import pyautogui
        hands_api = mp.solutions.hands
    except Exception as exc:
        print("[Gestures] Dependencies unavailable; gesture control disabled:", exc)
        return

    cap = None
    for index in range(3):
        candidate = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if candidate.isOpened():
            ok, frame = candidate.read()
            if ok and frame is not None:
                cap = candidate
                break
        candidate.release()
    if cap is None:
        print("[Gestures] No webcam detected; voice control remains available.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    screen_w, screen_h = pyautogui.size()
    smooth_x = smooth_y = None
    last_click = 0.0
    last_scroll = 0.0
    previous_two_finger_y = None
    print("[Gestures] Active: index finger moves pointer; thumb-index pinch clicks; two fingers scroll.")
    try:
        with hands_api.Hands(static_image_mode=False, max_num_hands=1,
                             min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    lm = result.multi_hand_landmarks[0].landmark
                    index_up = lm[8].y < lm[6].y
                    middle_up = lm[12].y < lm[10].y
                    ring_down = lm[16].y > lm[14].y
                    pinch = ((lm[4].x-lm[8].x)**2 + (lm[4].y-lm[8].y)**2) ** 0.5 < 0.045

                    if index_up and ring_down:
                        tx = max(0, min(screen_w-1, int(lm[8].x * screen_w)))
                        ty = max(0, min(screen_h-1, int(lm[8].y * screen_h)))
                        smooth_x = tx if smooth_x is None else int(0.65*smooth_x + 0.35*tx)
                        smooth_y = ty if smooth_y is None else int(0.65*smooth_y + 0.35*ty)
                        pyautogui.moveTo(smooth_x, smooth_y, duration=0)
                    if pinch and time.time()-last_click > 0.7:
                        pyautogui.click()
                        last_click = time.time()
                    if index_up and middle_up:
                        two_finger_y = (lm[8].y + lm[12].y) / 2
                        if previous_two_finger_y is not None and time.time()-last_scroll > 0.12:
                            movement = two_finger_y - previous_two_finger_y
                            if abs(movement) > 0.025:
                                pyautogui.scroll(-3 if movement < 0 else 3)
                                last_scroll = time.time()
                        previous_two_finger_y = two_finger_y
                    else:
                        previous_two_finger_y = None
                time.sleep(0.025)
    except Exception as exc:
        print("[Gestures] Stopped after error:", repr(exc))
    finally:
        cap.release()

def start_gesture_control():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_worker, name="ADRAXO-Gestures", daemon=True).start()
