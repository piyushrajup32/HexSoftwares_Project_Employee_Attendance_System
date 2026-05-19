import face_recognition
import os
import pickle

# Dataset path
DATASET_DIR = "dataset"

known_encodings = []
known_names = []

# Loop through employees
for employee_folder in os.listdir(DATASET_DIR):

    employee_path = os.path.join(
        DATASET_DIR,
        employee_folder
    )

    for image_name in os.listdir(employee_path):

        image_path = os.path.join(
            employee_path,
            image_name
        )

        try:

            image = face_recognition.load_image_file(
                image_path
            )

            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:

                known_encodings.append(encodings[0])

                known_names.append(employee_folder)

        except Exception as e:
            print(e)

# Save encodings
os.makedirs("encodings", exist_ok=True)

with open("encodings/face_encodings.pkl", "wb") as f:

    pickle.dump(
        {
            "encodings": known_encodings,
            "names": known_names
        },
        f
    )

print("Face Encodings Saved Successfully!")