import face_recognition
import os
import pickle

known_faces = []
known_names = []

dataset_path = "dataset"

for file in os.listdir(dataset_path):

    image = face_recognition.load_image_file(
        f"{dataset_path}/{file}"
    )

    encoding = face_recognition.face_encodings(image)[0]

    known_faces.append(encoding)

    name = os.path.splitext(file)[0]

    known_names.append(name)

data = {
    "encodings": known_faces,
    "names": known_names
}

with open("faces.pkl", "wb") as f:
    pickle.dump(data, f)

print("Faces Registered Successfully")