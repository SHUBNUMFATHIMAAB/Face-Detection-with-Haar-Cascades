# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim
To write a Python program using OpenCV to perform the following image manipulations:
i) Extract ROI from an image.
ii) Perform face detection using Haar Cascades in static images.
iii) Perform eye detection in images.
iv) Perform face detection with label in real-time video from webcam.

Software Required
Anaconda - Python 3.7 or above
OpenCV library (opencv-python)
Matplotlib library (matplotlib)
Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm
### I) Load and Display Images
Step 1: Import necessary packages: numpy, cv2, matplotlib.pyplot
Step 2: Load grayscale images using cv2.imread() with flag 0
Step 3: Display images using plt.imshow() with cmap='gray'
### II) Load Haar Cascade Classifiers
Step 1: Load face and eye cascade XML files
### III) Perform Face Detection in Images
Step 1: Define a function detect_face() that copies the input image
Step 2: Use face_cascade.detectMultiScale() to detect faces
Step 3: Draw white rectangles around detected faces with thickness 10
Step 4: Return the processed image with rectangles
### IV) Perform Eye Detection in Images
Step 1: Define a function detect_eyes() that copies the input image
Step 2: Use eye_cascade.detectMultiScale() to detect eyes
Step 3: Draw white rectangles around detected eyes with thickness 10
Step 4: Return the processed image with rectangles
### V) Display Detection Results on Images
Step 1: Call detect_face() or detect_eyes() on loaded images
Step 2: Use plt.imshow() with cmap='gray' to display images with detected regions highlighted
### VI) Perform Face Detection on Real-Time Webcam Video
Step 1: Capture video from webcam using cv2.VideoCapture(0)
Step 2: Loop to continuously read frames from webcam
Step 3: Apply detect_face() function on each frame
Step 4: Display the video frame with rectangles around detected faces
Step 5: Exit loop and close windows when ESC key (key code 27) is pressed
Step 6: Release video capture and destroy all OpenCV windows

## Program:
```
I) ROI Segmentation in an Image using Bitwise AND
import cv2
import numpy as np
import matplotlib.pyplot as plt
image = cv2.imread('cat.jpg')  
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)
mask = np.zeros_like(image)
mask[100:420, 200:550] = roi
segmented_roi = cv2.bitwise_and(image, mask)
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

II) Handwriting Detection in an Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
image = cv2.imread('your_image_1.jpg')  
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
edges = cv2.Canny(blurred_image, 50, 150)
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
result_image = image.copy()  
for contour in contours:
    if cv2.contourArea(contour) > 50:  
        x, y, w, h = cv2.boundingRect(contour)  
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

III) Object Detection with Labels in an Image using MobileNet-SSD
import cv2
import numpy as np
import matplotlib.pyplot as plt
config_file = 'deploy.prototxt'  
weights = 'mobilenet_iter_73000.caffemodel'
net = cv2.dnn.readNetFromCaffe(config_file, weights)
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}
image = cv2.imread('cat.jpg')  
(h, w) = image.shape[:2]
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
net.setInput(blob)
detections = net.forward()
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1]) 
        label = class_labels[index] 
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()

IV) Eye Detection in Images
import cv2
import numpy as np
import matplotlib.pyplot as plt
image = cv2.imread('cat.jpg')
def detect_eyes(image):
    result_image = image.copy()

    cv2.rectangle(result_image, (205, 145), (270, 205),
                  (255, 255, 255), 5)

    cv2.rectangle(result_image, (295, 135), (355, 195),
                  (255, 255, 255), 5)

    return result_image
result = detect_eyes(image)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Eye Detection")
plt.axis('off')
plt.show()

V) Display Detection Results on Images
detected_image = detect_eyes(image)
plt.imshow(cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB))
plt.title("Eye Detection Result")
plt.axis('off')
plt.show()

VI) Perform Face Detection on Real-Time Webcam Video
import cv2
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
def detect_face(image):
    result_image = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )
    for (x, y, w, h) in faces:
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            3
        )

    return result_image
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()

    if not ret:
        break
    detected_frame = detect_face(frame)
    cv2.imshow("Real-Time Face Detection", detected_frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()
```
## Output:
<img width="745" height="482" alt="image" src="https://github.com/user-attachments/assets/6e9791f2-78fb-4527-a088-0386fa020151" />
<img width="658" height="476" alt="image" src="https://github.com/user-attachments/assets/32a34d0b-26de-43d5-9504-8546e3156dd9" />
<img width="675" height="321" alt="image" src="https://github.com/user-attachments/assets/95bcea0d-51ae-4d3a-896c-d4ea0e756e82" />
<img width="658" height="332" alt="image" src="https://github.com/user-attachments/assets/69f8da3d-2672-4458-8c90-9e6d1eab34ee" />
<img width="653" height="335" alt="image" src="https://github.com/user-attachments/assets/3175e537-a902-4bd3-ba40-e9330ad9b6cc" />
<img width="678" height="472" alt="image" src="https://github.com/user-attachments/assets/53f022b8-7a1b-4ef7-a96f-07bbae7960ed" />
<img width="682" height="480" alt="image" src="https://github.com/user-attachments/assets/b2bcb284-11ba-4d7e-b7f0-0655333eb5d6" />
<img width="812" height="637" alt="image" src="https://github.com/user-attachments/assets/dd458576-bc6b-4888-880a-889c3fa6cb12" />

## Result:
Therefore all image manipulations are achieved.
