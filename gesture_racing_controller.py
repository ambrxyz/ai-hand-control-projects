import cv2
import mediapipe as mp
import pyautogui
import time
import math

# -------- SETTINGS --------
MAX_NUM_HANDS = 1
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

# Zones (0-1 of width/height) – thoda easy rakhe
LEFT_ZONE = 0.35
RIGHT_ZONE = 0.65
TOP_ZONE = 0.55   # isse upar jaoge to accelerate
BOTTOM_ZONE = 0.80  # isse neeche jaoge to brake

PINCH_THRESHOLD = 0.06      # nitro gesture distance
NITRO_COOLDOWN = 1.0        # seconds

# Actions ke keys – har action ke liye 2 keys (WASD + arrows)
ACTION_KEYS = {
    "left":     ['a', 'left'],
    "right":    ['d', 'right'],
    "throttle": ['w', 'up'],
    "brake":    ['s', 'down'],
    "nitro":    ['f'],      # yahan aur keys add kar sakte
}

# --------------------------

pyautogui.PAUSE = 0  # keys fast bhejne ke liye

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=MAX_NUM_HANDS,
    min_detection_confidence=DETECTION_CONFIDENCE,
    min_tracking_confidence=TRACKING_CONFIDENCE
)

cap = cv2.VideoCapture(0)

state = {
    "left": False,
    "right": False,
    "throttle": False,
    "brake": False,
}

last_nitro_time = 0

def set_action_state(action_name, pressed):
    """State change par hi keyDown/Up kare."""
    global state
    if state[action_name] == pressed:
        return
    state[action_name] = pressed

    for key in ACTION_KEYS[action_name]:
        if pressed:
            pyautogui.keyDown(key)
        else:
            pyautogui.keyUp(key)

print("\n=== Hand Racing Control v2 ===")
print("Steps:")
print("1) Pehle is script ko run karo.")
print("2) Camera window me apna haath dekh lo.")
print("3) Browser game window me click karo (focus game par hona chahiye).")
print("   Ab jitni bhi keys bheji jayengi, wo game ko jayengi.")
print("Quit karne ke liye camera window me 'q' dabao.\n")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)
    hand_detected = False

    # zone lines
    cv2.line(frame, (int(LEFT_ZONE * w), 0), (int(LEFT_ZONE * w), h), (255, 255, 255), 1)
    cv2.line(frame, (int(RIGHT_ZONE * w), 0), (int(RIGHT_ZONE * w), h), (255, 255, 255), 1)
    cv2.line(frame, (0, int(TOP_ZONE * h)), (w, int(TOP_ZONE * h)), (255, 255, 255), 1)
    cv2.line(frame, (0, int(BOTTOM_ZONE * h)), (w, int(BOTTOM_ZONE * h)), (255, 255, 255), 1)

    steering_text = "NONE"
    speed_text = "NONE"
    nitro_text = ""

    if results.multi_hand_landmarks:
        hand_detected = True
        lm = results.multi_hand_landmarks[0]

        idx_tip = lm.landmark[8]
        x = int(idx_tip.x * w)
        y = int(idx_tip.y * h)

        cv2.circle(frame, (x, y), 10, (0, 255, 0), cv2.FILLED)

        # ----- LEFT / RIGHT -----
        if x < LEFT_ZONE * w:
            set_action_state("left", True)
            set_action_state("right", False)
            steering_text = "LEFT"
        elif x > RIGHT_ZONE * w:
            set_action_state("right", True)
            set_action_state("left", False)
            steering_text = "RIGHT"
        else:
            set_action_state("left", False)
            set_action_state("right", False)
            steering_text = "STRAIGHT"

        # ----- THROTTLE / BRAKE -----
        if y < TOP_ZONE * h:
            set_action_state("throttle", True)
            set_action_state("brake", False)
            speed_text = "ACCELERATE"
        elif y > BOTTOM_ZONE * h:
            set_action_state("brake", True)
            set_action_state("throttle", False)
            speed_text = "BRAKE"
        else:
            set_action_state("throttle", False)
            set_action_state("brake", False)
            speed_text = "COAST"

        # ----- NITRO (pinch) -----
        thumb_tip = lm.landmark[4]
        dx = idx_tip.x - thumb_tip.x
        dy = idx_tip.y - thumb_tip.y
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < PINCH_THRESHOLD:
            now = time.time()
            if now - last_nitro_time > NITRO_COOLDOWN:
                for key in ACTION_KEYS["nitro"]:
                    pyautogui.press(key)
                last_nitro_time = now
                nitro_text = "NITRO!"
        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    else:
        # koi haath nahi -> sab key release
        set_action_state("left", False)
        set_action_state("right", False)
        set_action_state("throttle", False)
        set_action_state("brake", False)
        cv2.putText(frame, "NO HAND", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"STEER: {steering_text}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"SPEED: {speed_text}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "PINCH = NITRO", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Hand Racing Control v2", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# exit par ensure sab release
for action in ["left", "right", "throttle", "brake"]:
    if state[action]:
        set_action_state(action, False)

cap.release()
cv2.destroyAllWindows()
