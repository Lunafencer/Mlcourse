import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False#中文问题

data_dir='data/NEU-CLS'
classes=['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']

images=[]
labels=[]
class_brightness=[]#存每个类别的平均亮度，画箱线图

for label_id,cls_name in enumerate(classes):
    folder=os.path.join(data_dir,cls_name)
    b_list=[]
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith('.bmp'):
            continue
        img_path=os.path.join(folder,fname)
        img=cv2.imread(img_path,cv2.IMREAD_GRAYSCALE)#单通道灰度读图→200x200

        images.append(img)
        labels.append(label_id)
        b_list.append(img.mean())

    class_brightness.append(b_list)
    print(f"{cls_name}: 读入 {len(b_list)} 张, 平均亮度 {np.mean(b_list):.1f}, 范围 [{min(b_list):.1f}, {max(b_list):.1f}]")
#画六类亮度分布箱线图
images=np.array(images)
labels=np.array(labels)
print("总图像矩阵形状：",images.shape)#1800,200,200
plt.figure(figsize=(8,4.5))
plt.boxplot(class_brightness,tick_labels=classes)
plt.ylabel('单张图片平均灰度值')
plt.title('六类缺陷图平均亮度分布')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('figures/01_brightness_boxplot.png',dpi=200)
plt.close()
#图像增强，h对比图
clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
fig,axes=plt.subplots(2,6,figsize=(12,4.5))
for i,cls_name in enumerate(classes):
    idx=np.where(labels==i)[0][10]
    raw_img=images[idx]
    enh_img=clahe.apply(raw_img)

    axes[0,i].imshow(raw_img,cmap='gray',vmin=0,vmax=255)
    axes[0,i].set_title(cls_name,fontsize=9)
    axes[0,i].axis('off')

    axes[1,i].imshow(enh_img,cmap='gray',vmin=0,vmax=255)
    axes[1,i].axis('off')

plt.suptitle('上行：原始灰度图 | 下行：CLAHE增强图')
plt.tight_layout()
plt.savefig('figures/01_clahe_compare.png',dpi=200)
plt.close()
print("数据探索完成，图片已保存到figures文件夹~")