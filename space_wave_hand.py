import cv2
import mediapipe as mp
import pyautogui
import time
import math

# ---------- SETTINGS ----------
PINCH_THRESHOLD = 0.06   # jitna chhota utna sensitive (0.05–0.08 try kar sakte ho)
DETECTION_CONF = 0.7
TRACKING_CONF = 0.6

# press hone par kya kare
USE_SPACE = True         # spacebar hold
USE_MOUSE = True         # left mouse hold

# ------------------------------

mp_hands = mp.solutions.hands 
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=DETECTION_CONF,
    min_tracking_confidence=TRACKING_CONF
)

cap = cv2.VideoCapture(0)

pressed = False   # current game button state

def press_button():
    global pressed
    if pressed:
        return
    pressed = True
    if USE_SPACE:
        pyautogui.keyDown('space')
    if USE_MOUSE:
        pyautogui.mouseDown(button='left')

def release_button():
    global pressed
    if not pressed:
        return
    pressed = False
    if USE_SPACE:
        pyautogui.keyUp('space')
    if USE_MOUSE:
        pyautogui.mouseUp(button='left')


print("\n=== SPACE WAVE – HAND CONTROL ===")
print("Steps:")
print("1) Browser me game open karo (wave wala).")
print("2) Game ko aise zoom/position karo ki game screen roughly center me ho.")
print("3) Ab is script ko run karo.")
print("   - 5 sec ke andar browser me jao, game ke tab ko saamne lao.")
print("   - Script khud screen ke center par click karegi (game ko focus mil jayega).")
print("4) Uske baad pinch (thumb + index) = PRESS, chhodo = RELEASE.")
print("Quit: camera window me 'q' dabao.\n")

# 5 sec countdown focus ke liye
for i in range(5, 0, -1):
    print(f"Game pe focus karo... auto-click in {i} sec")
    time.sleep(1)

# center of screen click – game ko focus dene ke liye
screen_w, screen_h = pyautogui.size()
pyautogui.click(screen_w // 2, screen_h // 2)
print("Clicked center of screen for game focus.\nControls ON.\n")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    status_text = "NO HAND"
    pinch_text = ""

    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0]

        # index tip (8) & thumb tip (4)
        idx = lm.landmark[8]
        th = lm.landmark[4]

        # draw hand
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        x_i, y_i = int(idx.x * w), int(idx.y * h)
        x_t, y_t = int(th.x * w), int(th.y * h)

        cv2.circle(frame, (x_i, y_i), 8, (0, 255, 0), cv2.FILLED)
        cv2.circle(frame, (x_t, y_t), 8, (0, 255, 0), cv2.FILLED)
        cv2.line(frame, (x_i, y_i), (x_t, y_t), (0, 255, 0), 2)

        # normalized distance
        dx = idx.x - th.x
        dy = idx.y - th.y
        dist = math.sqrt(dx*dx + dy*dy)

        if dist < PINCH_THRESHOLD:
            press_button()
            status_text = "PRESSING"
            pinch_text = "PINCH = ON"
        else:
            release_button()
            status_text = "RELEASED"
            pinch_text = "OPEN HAND"

    else:
        # haath gayab -> release for safety
        release_button()

    cv2.putText(frame, f"STATE: {status_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, pinch_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, "PINCH (thumb+index) = hold click/space",
                (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Space Wave Hand Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

release_button()
cap.release()
cv2.destroyAllWindows()
