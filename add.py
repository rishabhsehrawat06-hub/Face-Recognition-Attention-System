import cv2
import os

IMAGE_PATH = "student_images"

if not os.path.exists(IMAGE_PATH):
    os.makedirs(IMAGE_PATH)

name = input("Enter student name: ").strip()

cap = cv2.VideoCapture(0)

print("Camera started.")
print("Press SPACE to capture image.")
print("Press Q to quit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Camera not opening")
        break

    cv2.imshow("Capture Student Face", frame)

    key = cv2.waitKey(1)

    if key == ord(" "):
        file_path = os.path.join(IMAGE_PATH, name + ".jpg")
        cv2.imwrite(file_path, frame)
        print("Image saved as:", file_path)
        break

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()