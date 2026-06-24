import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime

with open("faces.pkl", "rb") as f:
    data = pickle.load(f)

known_faces = data["encodings"]
known_names = data["names"]

attendance_marked = set()

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        matches = face_recognition.compare_faces(
            known_faces,
            face_encoding
        )

        name = "Unknown"

        if True in matches:

            match_index = matches.index(True)

            name = known_names[match_index]

            if name not in attendance_marked:

                attendance_marked.add(name)

                current_time = datetime.now().strftime(
                    "%H:%M:%S"
                )

                df = pd.read_csv(
                    "attendance.csv"
                )

                df.loc[len(df)] = [
                    name,
                    current_time
                ]

                df.to_csv(
                    "attendance.csv",
                    index=False
                )

                print(
                    f"{name} Marked Present"
                )

        top,right,bottom,left = face_location

        cv2.rectangle(
            frame,
            (left,top),
            (right,bottom),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            name,
            (left,top-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Attendance System",
        frame
    )

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()