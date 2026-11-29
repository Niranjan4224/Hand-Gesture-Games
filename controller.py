import cv2
import mediapipe as mp
import math
import pyautogui
import time


# =========================================================
# SETTINGS
# =========================================================

RADIUS = 150

# Steering sensitivity
DEAD_ZONE = 90

# Nitro key
NITRO_KEY = "space"


# =========================================================
# CURRENT KEYS
# =========================================================

current_steering = None
current_movement = None
nitro_pressed = False


# =========================================================
# MEDIAPIPE TASKS API
# =========================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


landmarker = HandLandmarker.create_from_options(options)


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    exit()


font = cv2.FONT_HERSHEY_SIMPLEX


# =========================================================
# KEY FUNCTIONS
# =========================================================

def release_all_keys():

    global current_steering
    global current_movement
    global nitro_pressed

    if current_steering:
        pyautogui.keyUp(current_steering)
        current_steering = None

    if current_movement:
        pyautogui.keyUp(current_movement)
        current_movement = None

    if nitro_pressed:
        pyautogui.keyUp(NITRO_KEY)
        nitro_pressed = False


def set_steering(key):

    global current_steering

    if current_steering == key:
        return

    if current_steering:
        pyautogui.keyUp(current_steering)

    if key:
        pyautogui.keyDown(key)

    current_steering = key


def set_movement(key):

    global current_movement

    if current_movement == key:
        return

    if current_movement:
        pyautogui.keyUp(current_movement)

    if key:
        pyautogui.keyDown(key)

    current_movement = key


def set_nitro(active):

    global nitro_pressed

    if active and not nitro_pressed:

        pyautogui.keyDown(NITRO_KEY)
        nitro_pressed = True

    elif not active and nitro_pressed:

        pyautogui.keyUp(NITRO_KEY)
        nitro_pressed = False


# =========================================================
# HAND SHAPE DETECTION
# =========================================================

def count_extended_fingers(hand):

    tips = [8, 12, 16, 20]

    pip = [6, 10, 14, 18]

    extended = 0

    for tip, joint in zip(tips, pip):

        if hand[tip].y < hand[joint].y:
            extended += 1

    return extended


def is_fist(hand):

    return count_extended_fingers(hand) <= 1


def is_open_hand(hand):

    return count_extended_fingers(hand) >= 3


def is_two_finger(hand):

    return count_extended_fingers(hand) == 2


# =========================================================
# MAIN LOOP
# =========================================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        continue


    # Mirror camera
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape


    # =====================================================
    # MEDIAPIPE
    # =====================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    result = landmarker.detect(mp_image)


    wrists = []
    hands = []


    # =====================================================
    # GET HANDS
    # =====================================================

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            hands.append(hand)

            # Wrist
            wrist = hand[0]

            x = int(wrist.x * width)
            y = int(wrist.y * height)

            wrists.append((x, y))


            # Draw landmarks
            for landmark in hand:

                px = int(
                    landmark.x * width
                )

                py = int(
                    landmark.y * height
                )

                cv2.circle(
                    frame,
                    (px, py),
                    4,
                    (0, 255, 0),
                    -1
                )


    # =====================================================
    # TWO HANDS
    # =====================================================

    if len(wrists) == 2:

        # -------------------------------------------------
        # SORT HANDS LEFT / RIGHT
        # -------------------------------------------------

        if wrists[0][0] < wrists[1][0]:

            left_x, left_y = wrists[0]
            right_x, right_y = wrists[1]

            left_hand = hands[0]
            right_hand = hands[1]

        else:

            left_x, left_y = wrists[1]
            right_x, right_y = wrists[0]

            left_hand = hands[1]
            right_hand = hands[0]


        # -------------------------------------------------
        # MIDPOINT
        # -------------------------------------------------

        center_x = int(
            (left_x + right_x) / 2
        )

        center_y = int(
            (left_y + right_y) / 2
        )


        # -------------------------------------------------
        # WRIST POINTS
        # -------------------------------------------------

        cv2.circle(
            frame,
            (left_x, left_y),
            10,
            (0, 0, 255),
            -1
        )

        cv2.circle(
            frame,
            (right_x, right_y),
            10,
            (0, 0, 255),
            -1
        )


        # -------------------------------------------------
        # CONNECT HANDS
        # -------------------------------------------------

        cv2.line(
            frame,
            (left_x, left_y),
            (right_x, right_y),
            (195, 255, 62),
            8
        )


        # =================================================
        # VIRTUAL STEERING WHEEL
        # =================================================

        dx = right_x - left_x
        dy = right_y - left_y

        angle = math.degrees(
            math.atan2(dy, dx)
        )

        cv2.circle(
            frame,
            (center_x, center_y),
            RADIUS,
            (195, 255, 62),
            15
        )


        angle_rad = math.radians(angle)


        # Main spoke
        spoke_x1 = int(
            center_x -
            RADIUS * math.cos(angle_rad)
        )

        spoke_y1 = int(
            center_y -
            RADIUS * math.sin(angle_rad)
        )

        spoke_x2 = int(
            center_x +
            RADIUS * math.cos(angle_rad)
        )

        spoke_y2 = int(
            center_y +
            RADIUS * math.sin(angle_rad)
        )


        cv2.line(
            frame,
            (spoke_x1, spoke_y1),
            (spoke_x2, spoke_y2),
            (195, 255, 62),
            15
        )


        # Second spoke
        perpendicular = (
            angle_rad + math.pi / 2
        )


        spoke2_x = int(
            center_x +
            RADIUS * 0.75 *
            math.cos(perpendicular)
        )

        spoke2_y = int(
            center_y +
            RADIUS * 0.75 *
            math.sin(perpendicular)
        )


        cv2.line(
            frame,
            (center_x, center_y),
            (spoke2_x, spoke2_y),
            (195, 255, 62),
            15
        )


        # Center
        cv2.circle(
            frame,
            (center_x, center_y),
            12,
            (195, 255, 62),
            -1
        )


        # =================================================
        # HAND SHAPES
        # =================================================

        left_fist = is_fist(left_hand)
        right_fist = is_fist(right_hand)

        left_open = is_open_hand(left_hand)
        right_open = is_open_hand(right_hand)

        left_two = is_two_finger(left_hand)
        right_two = is_two_finger(right_hand)


        # =================================================
        # NITRO + ACCELERATION
        # =================================================

        if left_two and right_two:

            movement = "NITRO + ACCELERATE"

            set_movement("w")

            set_nitro(True)

        else:

            set_nitro(False)


            # =================================================
            # ACCELERATION / BRAKE
            # =================================================

            if left_fist and right_fist:

                movement = "ACCELERATE"

                set_movement("w")


            elif left_open and right_open:

                movement = "BRAKE / REVERSE"

                set_movement("s")


            else:

                movement = "COAST"

                set_movement(None)


        # =================================================
        # STEERING
        # =================================================

        if left_y > right_y + DEAD_ZONE:

            direction = "TURN LEFT"

            set_steering("a")


        elif right_y > left_y + DEAD_ZONE:

            direction = "TURN RIGHT"

            set_steering("d")


        else:

            direction = "KEEP STRAIGHT"

            set_steering(None)


        # =================================================
        # DISPLAY
        # =================================================

        cv2.putText(
            frame,
            direction,
            (30, 50),
            font,
            1.0,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )


        cv2.putText(
            frame,
            movement,
            (30, 90),
            font,
            0.8,
            (0, 255, 255),
            3,
            cv2.LINE_AA
        )


        vertical_difference = left_y - right_y


        cv2.putText(
            frame,
            f"Hand difference: {vertical_difference}",
            (30, 125),
            font,
            0.7,
            (255, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"Dead Zone: {DEAD_ZONE}",
            (30, 155),
            font,
            0.7,
            (255, 255, 255),
            2
        )


        # =================================================
        # NITRO INDICATOR
        # =================================================

        if left_two and right_two:

            cv2.putText(
                frame,
                "NITRO ACTIVE - SPACE",
                (30, 200),
                font,
                0.8,
                (0, 165, 255),
                3,
                cv2.LINE_AA
            )


    # =====================================================
    # ONE HAND
    # =====================================================

    elif len(wrists) == 1:

        release_all_keys()

        cv2.putText(
            frame,
            "SHOW BOTH HANDS",
            (30, 50),
            font,
            1.0,
            (0, 255, 0),
            3
        )


    # =====================================================
    # NO HANDS
    # =====================================================

    else:

        release_all_keys()

        cv2.putText(
            frame,
            "SHOW BOTH HANDS",
            (30, 50),
            font,
            1.0,
            (0, 255, 0),
            3
        )


    # =====================================================
    # DISPLAY CAMERA
    # =====================================================

    cv2.imshow(
        "Universal Gesture Racing Controller",
        frame
    )


    # =====================================================
    # QUIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# CLEANUP
# =========================================================

release_all_keys()

cap.release()
dwwssw
landmarker.close()

cv2.destroyAllWindows()