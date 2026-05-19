import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime
import os
import numpy as np

# =========================
# LOAD TRAINED MODEL
# =========================

ENCODING_FILE = "encodings/face_encodings.pkl"

if not os.path.exists(ENCODING_FILE):

    print("No trained model found!")
    print("Run train_model.py first")

    exit()

with open(ENCODING_FILE, "rb") as f:

    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

print("Face encodings loaded successfully!")

# =========================
# START CAMERA
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Camera not working!")
    exit()

print("Attendance system started!")

# =========================
# ATTENDANCE MEMORY
# =========================

attendance_marked = []

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # =========================
    # RESIZE FRAME
    # =========================

    small_frame = cv2.resize(
        frame,
        (0, 0),
        fx=0.25,
        fy=0.25
    )

    # =========================
    # CONVERT TO RGB
    # =========================

    rgb_small_frame = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB
    )

    # =========================
    # DETECT FACES
    # =========================

    face_locations = face_recognition.face_locations(
        rgb_small_frame,
        model="hog"
    )

    face_encodings = face_recognition.face_encodings(
        rgb_small_frame,
        face_locations
    )

    # =========================
    # PROCESS EACH FACE
    # =========================

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        # =========================
        # FACE MATCHING
        # =========================

        matches = face_recognition.compare_faces(
            known_encodings,
            face_encoding,
            tolerance=0.5
        )

        face_distances = face_recognition.face_distance(
            known_encodings,
            face_encoding
        )

        name = "Unknown"

        confidence = 0

        if len(face_distances) > 0:

            best_match_index = np.argmin(
                face_distances
            )

            confidence = (
                1 - face_distances[best_match_index]
            ) * 100

            if matches[best_match_index]:

                name = known_names[
                    best_match_index
                ]

        # =========================
        # SCALE FACE LOCATION
        # =========================

        top, right, bottom, left = face_location

        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # =========================
        # BOX COLOR
        # =========================

        if name == "Unknown":

            color = (0, 0, 255)

        else:

            color = (0, 255, 0)

        # =========================
        # DRAW RECTANGLE
        # =========================

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            color,
            3
        )

        # =========================
        # LABEL BACKGROUND
        # =========================

        cv2.rectangle(
            frame,
            (left, bottom - 40),
            (right, bottom),
            color,
            -1
        )

        # =========================
        # DISPLAY TEXT
        # =========================

        display_text = (
            f"{name} | "
            f"{confidence:.1f}%"
        )

        cv2.putText(
            frame,
            display_text,
            (left + 6, bottom - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2
        )

        # =========================
        # MARK ATTENDANCE
        # =========================

        if name != "Unknown":

            if name not in attendance_marked:

                attendance_marked.append(name)

                now = datetime.now()

                date_string = now.strftime(
                    "%Y-%m-%d"
                )

                time_string = now.strftime(
                    "%H:%M:%S"
                )

                attendance_data = {

                    "Name": [name],
                    "Date": [date_string],
                    "Time": [time_string]

                }

                df = pd.DataFrame(
                    attendance_data
                )

                os.makedirs(
                    "attendance",
                    exist_ok=True
                )

                file_path = (
                    f"attendance/"
                    f"attendance_{date_string}.csv"
                )

                # =========================
                # SAVE CSV
                # =========================

                if os.path.exists(file_path):

                    df.to_csv(
                        file_path,
                        mode='a',
                        header=False,
                        index=False
                    )

                else:

                    df.to_csv(
                        file_path,
                        index=False
                    )

                print(
                    f"Attendance Marked: {name}"
                )

    # =========================
    # SHOW WINDOW
    # =========================

    cv2.imshow(
        "AI Employee Attendance System",
        frame
    )

    # =========================
    # EXIT KEY
    # =========================

    if cv2.waitKey(1) & 0xFF == ord('q'):

        break

# =========================
# RELEASE CAMERA
# =========================

cap.release()

cv2.destroyAllWindows()