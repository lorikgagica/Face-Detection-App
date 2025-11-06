import cv2
import numpy as np

# Download these files from OpenCV's official GitHub if you don't have them:
# https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt
# https://huggingface.co/Durraiya/res10_300x300_ssd_iter_140000_fp16.caffemodel/tree/main

MODEL_FILE = 'res10_300x300_ssd_iter_140000_fp16.caffemodel'
CONFIG_FILE = 'deploy.prototxt'

net = cv2.dnn.readNetFromCaffe(CONFIG_FILE, MODEL_FILE)

def detect_faces_dnn(image):
    h, w = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), [104, 117, 123], False, False)
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"Face: {confidence*100:.1f}%"
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    return image

def detect_faces_from_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("Image not found.")
        return
    result = detect_faces_dnn(image)
    cv2.imshow("DNN Face Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def detect_faces_from_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result = detect_faces_dnn(frame)
        cv2.imshow("DNN Real-Time Face Detection", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

print("Choose an option:\n1. Detect faces from an image\n2. Detect faces from webcam")
choice = input("Enter 1 or 2: ")

if choice == "1":
    image_path = input("Enter image path: ")
    detect_faces_from_image(image_path)
elif choice == "2":
    detect_faces_from_webcam()
else:
    print("Invalid choice. Exiting.")





# import cv2

# # Load Haar cascase classifier
# face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# # # Load image
# # image = cv2.imread("face.jpg")
# # gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# # # Detect Faces
# # faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))

# # # Draw rectangles around detected faces
# # for (x, y, w, h) in faces:
# # 	cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# # # Show the image
# # cv2.imshow("Face Detection", image)
# # cv2.waitKey(0)
# # cv2.destroyAllWindows()

# # Initialize webcam
# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     # Detect faces
#     faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

#     # Draw rectangles around detected faces
#     for (x, y, w, h) in faces:
#         cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#     # Display result
#     cv2.imshow("Real-Time Face Detection", frame)

#     # Press 'q' to quit
#     if cv2.waitKey(1) & 0xFF == ord("q"):
#         break

# # Release resources
# cap.release()
# cv2.destroyAllWindows()




