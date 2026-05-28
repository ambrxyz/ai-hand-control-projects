import cv2
import mediapipe as mp
import pyautogui
import time

# Safety: disable fail-safe so mouse corner par jana se error na aaye
pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands

# Open webcam
cap = cv2.VideoCapture(0)

# Resize size for processing
FRAME_W, FRAME_H = 640, 480

# Cooldown between key presses so game stable rahe
last_action_time = 0
COOLDOWN = 0.25  # seconds


def press_key(key):
    """
    Safely press a key with cooldown so it doesn't spam.
    key: "left", "right", "up", "down"
    """
    global last_action_time
    now = time.time()
    if now - last_action_time > COOLDOWN:
        pyautogui.press(key)
        last_action_time = now
        print("Pressed:", key)


def main():
    with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6) as hands:

        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read from webcam")
                break

            # Mirror the frame (like a mirror)
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            h, w, _ = frame.shape
            cx, cy = None, None  # hand center

            if results.multi_hand_landmarks:
                # Only first detected hand
                hand_landmarks = results.multi_hand_landmarks[0]

                # Landmark 9 ~ center of palm
                lm = hand_landmarks.landmark[9]
                cx, cy = int(lm.x * w), int(lm.y * h)

                # Draw center point
                cv2.circle(frame, (cx, cy), 10, (255, 0, 0), -1)

            # Define guide zones
            center_x = w // 2
            left_border = center_x - 90
            right_border = center_x + 90

            upper_border = h // 3
            lower_border = 2 * h // 3

            # Draw visual guides
            cv2.line(frame, (center_x, 0), (center_x, h), (0, 255, 0), 1)
            cv2.line(frame, (left_border, 0), (left_border, h), (0, 255, 0), 1)
            cv2.line(frame, (right_border, 0), (right_border, h), (0, 255, 0), 1)

            cv2.line(frame, (0, upper_border), (w, upper_border), (0, 255, 0), 1)
            cv2.line(frame, (0, lower_border), (w, lower_border), (0, 255, 0), 1)

            # Show instructions
            cv2.putText(frame, "LEFT | CENTER | RIGHT", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "UP (Jump): Hand High", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "DOWN (Slide): Hand Low", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "ESC to Quit", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            if cx is not None and cy is not None:
                action = None

                # Horizontal: left / right
                if cx < left_border:
                    action = "left"
                elif cx > right_border:
                    action = "right"

                # Vertical: jump / slide take priority
                if cy < upper_border:
                    action = "up"     # Jump
                elif cy > lower_border:
                    action = "down"   # Slide

                if action:
                    press_key(action)

            cv2.imshow("Subway Surfer Hand Controller", frame)

            # ESC key to exit
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
