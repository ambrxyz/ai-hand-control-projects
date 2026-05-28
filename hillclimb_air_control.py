import cv2
import mediapipe as mp
import keyboard  # low-level key control
import time

mp_hands = mp.solutions.hands

# Open webcam
cap = cv2.VideoCapture(0)

FRAME_W, FRAME_H = 640, 480

last_action_time = 0
COOLDOWN = 0.18  # thoda fast response


def press_key(key):
    """
    Press a key (left, right, up, down) using keyboard library with cooldown.
    """
    global last_action_time
    now = time.time()
    if now - last_action_time > COOLDOWN:
        keyboard.press_and_release(key)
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

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            h, w, _ = frame.shape
            cx, cy = None, None

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                lm = hand_landmarks.landmark[9]  # palm center approx
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 10, (255, 0, 0), -1)

            # Center & zones
            center_x = w // 2
            left_border = center_x - 50   # little movement for LEFT
            right_border = center_x + 50  # little movement for RIGHT

            upper_border = (h // 2) - 70  # above = accelerate
            lower_border = (h // 2) + 70  # below = brake

            # Guide lines
            cv2.line(frame, (center_x, 0), (center_x, h), (0, 255, 0), 1)
            cv2.line(frame, (left_border, 0), (left_border, h), (0, 255, 0), 1)
            cv2.line(frame, (right_border, 0), (right_border, h), (0, 255, 0), 1)
            cv2.line(frame, (0, upper_border), (w, upper_border), (0, 255, 0), 1)
            cv2.line(frame, (0, lower_border), (w, lower_border), (0, 255, 0), 1)

            # Instructions for Hill Climb
            cv2.putText(frame, "HILL CLIMB HAND CONTROLS:", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, "UP (Gas): Hand HIGH", (10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "DOWN (Brake): Hand LOW", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "LEFT: Hand LEFT (Tilt back)", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "RIGHT: Hand RIGHT (Tilt fwd)", (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "ESC to Quit", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            action = None 

            if cx is not None and cy is not None:
                # Horizontal → tilt
                if cx < left_border:
                    action = "left"     # tilt back
                elif cx > right_border:
                    action = "right"    # tilt forward

                # Vertical → accelerate / brake (priority)
                if cy < upper_border:
                    action = "up"       # gas
                elif cy > lower_border:
                    action = "down"     # brake

                if action:
                    press_key(action)

            cv2.imshow("Hill Climb Hand Controller", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
