# create_test_image.py
import cv2
import numpy as np

img = np.zeros((352, 592, 3), dtype=np.uint8)

# Draw a white rectangle to simulate a gate
cv2.rectangle(img, (150, 100), (450, 300), (255, 255, 255), 3)

# Save
cv2.imwrite("test_gate.jpg", img)
print("Saved test_gate.jpg")
