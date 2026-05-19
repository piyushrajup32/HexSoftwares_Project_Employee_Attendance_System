import cv2
import os

# =========================
# CREATE DATASET
# =========================

os.makedirs("dataset", exist_ok=True)

# =========================
# EMPLOYEE DETAILS
# =========================

employee_name = input("Enter Employee Name: ")
employee_id = input("Enter Employee ID: ")

folder_name = f"dataset/{employee_name}_{employee_id}"

os.makedirs(folder_name, exist_ok=True)

# =========================
# FACE DETECTOR
# =========================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# =========================
# START CAMERA
# =========================

cap = cv2.VideoCapture(0)

count = 0

print("Look straight at camera...")
print("Capturing face images...")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100,100)
    )

    for (x, y, w, h) in faces:

        # Crop face
        face = frame[y:y+h, x:x+w]

        # Resize
        face = cv2.resize(face, (300,300))

        # Save image
        img_path = f"{folder_name}/{count}.jpg"

        cv2.imwrite(img_path, face)

        count += 1

        # Rectangle
        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}/30",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Register Employee",
        frame
    )

    # Stop at 30 images
    if count >= 30:
        break

    # Exit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()

print("Registration Complete!")