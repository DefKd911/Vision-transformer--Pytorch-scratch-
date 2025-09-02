import cv2
import matplotlib.pyplot as plt

img=cv2.imread('dataset/Emotions Dataset/Emotions Dataset/train/angry/8853.jpg_brightness_2.jpg')
img_rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.axis('off')
plt.show()