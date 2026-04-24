import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# مسار الصورة
image_path = "sample.jpg"

# قراءة الصورة
image_cv = cv2.imread(image_path)

# تحويل من BGR لـ RGB
image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

# 1️⃣ Grayscale
gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

# 2️⃣ Edge Detection
edges = cv2.Canny(image_cv, 100, 200)

# 3️⃣ Blur
blur = cv2.GaussianBlur(image_cv, (15, 15), 0)

# 4️⃣ Rotate
rotated = np.rot90(image_rgb)

# 5️⃣ 🎨 Cartoon Filter

# تحويل لرمادي
gray_cartoon = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

# تقليل النويز
gray_blur = cv2.medianBlur(gray_cartoon, 5)

# تحديد الحواف
edges_cartoon = cv2.adaptiveThreshold(
    gray_blur,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    9,
    9
)

# تنعيم الألوان
color = cv2.bilateralFilter(image_cv, 9, 250, 250)

# دمج الحواف مع الألوان
cartoon = cv2.bitwise_and(color, color, mask=edges_cartoon)

# تحويل الكارتون لـ RGB عشان matplotlib
cartoon_rgb = cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB)

# عرض النتائج
titles = ['Original', 'Gray', 'Edges', 'Blur', 'Rotated', 'Cartoon']
images = [image_rgb, gray, edges, blur, rotated, cartoon_rgb]

plt.figure(figsize=(12, 7))

for i in range(6):
    plt.subplot(2, 3, i+1)
    
    if i in [1, 2]:  # Gray & Edges
        plt.imshow(images[i], cmap='gray')
    else:
        plt.imshow(images[i])
    
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()

# حفظ الصورة
plt.savefig("output.png")

print("✅ تم حفظ الصورة باسم output.png")