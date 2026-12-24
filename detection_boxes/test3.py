import cv2
import matplotlib.pyplot as plt

path = r"D:\work\LAVIS\detection_boxes\zy2.jpg"
save_path = r"D:\work\LAVIS\detection_boxes\zy_resized.jpg"
#image = cv2.imread(path)  # 请替换为您的图像文件路径

#image_resized = cv2.resize(image, (480, 680))
#image_resized.save(save_path, dpi=(300.0, 300.0))
data = cv2.imread(path)[:, :, ::-1]
#new_data = cv2.resize(data, (480, 680))
plt.imshow(data)
plt.axis('off')
plt.xticks([])
plt.yticks([])
plt.savefig(save_path, dpi=300, bbox_inches='tight')
#cv2.imwrite(save_path, image_resized, dpi=(300.0, 300.0))