import json
import cv2
import torch
import  torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from PIL import Image
import torch.optim as optim
import os

json_path = "datasets/annotations/instances_val2017.json"
with open(json_path,'r') as f:
    coco_data = json.load(f)

images = coco_data['images']
annotations = coco_data['annotations']
categories = coco_data['categories']

print(f"共有{len(images)}张图片")
print(f"共有{len(annotations)}个检测目标")

print("第一张图片信息:", images[0])
print("第一个标注信息:", annotations[0])

class SimpleYOLOv1(nn.Module):
    def __init__(self, S=7, B=2, C=80):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.features = nn.Sequential(
            nn.Conv2d(3,64,kernel_size=7,stride=2,padding=3),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2,2),

            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(192),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(192, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(1024, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1)
        )
        self.fcs = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * S * S, 4096),
            nn.Dropout(0.5),
            nn.Linear(4096, S * S * (B * 5 + C))
        )

    def forward(self,x):
        x = self.features(x)
        x = self.fcs(x)
        out = x.view(-1, self.S, self.S, self.B * 5 + self.C)
        out = torch.sigmoid(out)
        return out

def calculate_iou(boxes_pred, boxes_labels):
    # 官方数据集的boxes坐标是[x_min, y_min, width, height]即左上角的 x 坐标、左上角的 y 坐标、矩形的宽度、矩形的高度
    # 之前已经用dataset统一标准化为x_cell，y_cell，w_norm,h_norm，预测框的坐标也一样，
    # 现在我设定函数接受的预测和目标的坐标是[cx，cy，w，h] 即基于全图的中心点的坐标和矩形的宽、高
    # 转换为全图坐标 [x_min, y_min, x_max, y_max]（左上角和右下角坐标），方便计算交并比。
    box1_x1 = boxes_pred[...,0] - boxes_pred[...,2]/2
    box1_y1 = boxes_pred[...,1] - boxes_pred[...,3]/2
    box1_x2 = boxes_pred[...,0] + boxes_pred[...,2]/2
    box1_y2 = boxes_pred[...,1] + boxes_pred[...,3]/2

    box2_x1 = boxes_labels[...,0] - boxes_labels[...,2]/2
    box2_y1 = boxes_labels[...,1] - boxes_labels[...,3]/2
    box2_x2 = boxes_labels[...,0] + boxes_labels[...,2]/2
    box2_y2 = boxes_labels[...,1] + boxes_labels[...,3]/2

    inter_x1 = torch.max(box1_x1, box2_x1)
    inter_y1 = torch.max(box1_y1, box2_y1)
    inter_x2 = torch.min(box1_x2,box2_x2)
    inter_y2 = torch.min(box1_y2,box2_y2)

    intersection = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)

    return intersection/ (box1_area + box2_area - intersection + 1e-6)

class YoLoLoss(nn.Module):
    def __init__(self, S=7, B=2, C=80):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_coord = 5.0
        self.lambda_noobj = 0.5

    def forward(self, predictions,target):
        # predictions:(N,S,S,B*5+C)
        # target:(N,S,S,5+C) 每个网格只包含一个真实框的信息
        # 1.坐标损失 仅对含有目标的网格的框进行计算，中心点均方差+高、宽开根号的均方差

        # 坐标转换 将[x_cell, y_cell] 转换为全图归一化中心点 [cx, cy]
        # 先计算每个区域生成的2个预测框与真实框的交并比
        iou_b1 = calculate_iou(predictions[..., 0:4], target[...,0:4])
        iou_b2 = calculate_iou(predictions[..., 5:9], target[...,0:4])
        ious = torch.cat([iou_b1.unsqueeze(0), iou_b2.unsqueeze(0)],dim = 0)
        iou_max, best_box = torch.max(ious,dim=0)
        exists_box = target[...,4:5] # 1表示有目标 0表示无目标
        # 挑选出最佳预测框 [x,y,w,h]
        choice_box =(1-best_box) * predictions[...,0:4] + best_box * predictions[...,5:9]
        # 将标签[xmin,ymin,w,h]转换为统一格式
        target_box= exists_box * torch.tensor([target[...,0] + target[...,2]/2, target[...,1] + target[...,3]/2 , target[2], target[3]])
        choice_box[...,2:4] = torch.sqrt(choice_box[...,2:4])
        target_box[...,2:4] = torch.sqrt(target_box[...,2:4])
        loss_xy = torch.mean((choice_box[...,0:2] - target_box[...,0:2]) ** 2)
        loss_wh = torch.mean((choice_box[...,2:4] - target_box[...,2:4]) ** 2)
        loss_1 = self.lambda_coord * (loss_xy + loss_wh)

        # 2. 目标置信度损失
        # 有目标置信度损失
        obj_mask = target[...,4] == 1
        pre_conf = (1-best_box) * predictions[...,4] + best_box * predictions[...,9]
        loss_obj = torch.mean( (pre_conf[obj_mask] - 1.0) **2 )
        # 无目标损失
        noobj_mask = target[...,4] == 0
        loss_noobj = torch.mean(pre_conf[noobj_mask] **2)
        loss_2 = loss_obj + self.lambda_noobj * loss_noobj

        # 3.分类损失
        loss_class = torch.mean((exists_box * predictions[...,10:] - exists_box * target[...,5:]) **2)
        total_loss = loss_1 + loss_2 + loss_class
        return total_loss

class COCOYoLoDataset(Dataset):
    def __init__(self,img_dir, json_path, S=7 ,B=2, C=80, img_size = 448):
        super().__init__()
        self.img_dir = img_dir
        self.S, self.B, self.C = S,B,C
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size,img_size)),
             transforms.ToTensor(),])
        with open(json_path,'r') as f:
            coco_data = json.load(f)
        self.images = coco_data['images']
        self.annotations = coco_data['annotations']
        #  self.annotations 是一个包含所有检测目标信息的列表，列表中的每一个元素都是一个字典，代表图像中的一个具体目标，如一个人，一辆车等
        # 该列表里包含了数据集里所有图片的所有目标，比如验证集有5000张图，总共30000个目标，这个列表长度就是30000，需要通过image_id去匹配它属于哪张图
        # {
        # "id": 125686, // 标注的唯一ID
        # "image_id": 242287, // 这张标注属于哪张图片（通过ID关联images列表）
        # "category_id": 1, // 目标的类别ID（例如1代表person）
        # "bbox": [19.23, 383.18, 314.5, 244.46], // 边界框[左上角x, 左上角y, 宽度w, 高度h]
        # "area": 42061.80, // 目标的像素面积
        # "segmentation": [[164.81, ...]], // 实例分割的轮廓坐标（YOLOv1用不到）
        # "iscrowd": 0 // 是否为密集群体（0 = 普通目标，1 = 密集群体）
        # }
        categories = sorted(coco_data['categories'], key=lambda x: x['id'])
        self.cat_id_to_idx = {cat['id']: idx for idx, cat in enumerate(categories)}

        # 建立image_id 到 annotations的映射
        self.id_to_anns = {}
        for ann in self.annotations:
            if ann['iscrowd'] == 1: continue
            img_id = ann['image_id']
            if img_id not in self.id_to_anns:
                self.id_to_anns[img_id] = []
            self.id_to_anns[img_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        # 把“图片所在的文件夹路径（self.img_dir）”和“图片的文件名（file_name）”拼接起来。得到一张图的完整路径
        img_path = os.path.join(self.img_dir,img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        img_w, img_h = image.size
        image = self.transform(image) # 把 PIL 图像转换成 PyTorch 张量（Tensor），形状从 (H, W, C) 变成 (C, H, W)，并且把像素值从 0~255 除以 255 变成 0.0~1.0 的浮点数。

        # 初始化 Target 张量 [S, S, 5+C]
        target = torch.zeros((self.S, self.S, 5 + self.C))

        if img_info['id'] in self.id_to_anns:
            for ann in self.id_to_anns[img_info['id']]:
                # COCO 格式 [x_min, y_min, w, h] 转 YOLO 归一化格式 [cx, cy, w, h]
                x_min, y_min, w, h = ann['bbox']
                cx = (x_min + w / 2.0) / img_w
                cy = (y_min + h / 2.0) / img_h
                w_norm = w / img_w
                h_norm = h / img_h

                # 确定目标落在哪个网格,把连续的浮点坐标（0~1），离散化映射到离散的网格索引（0~6）上,并防止越界
                col = int(cx * self.S)
                row = int(cy * self.S)
                if col >= self.S: col = self.S - 1
                if row >= self.S: row = self.S - 1

                # 将cx、xy转化为相对具体网格左上角的相对偏移量
                x_cell = cx * self.S - col
                y_cell = cy * self.S - row

                # 填入 Target (如果有多个目标落在同一个网格，后面的会覆盖前面的)
                target[row, col, 0] = x_cell
                target[row, col, 1] = y_cell
                target[row, col, 2] = w_norm
                target[row, col, 3] = h_norm
                target[row, col, 4] = 1.0  # 置信度设为 1
                cat_idx = self.cat_id_to_idx[ann['category_id']]
                target[row, col, 5 + cat_idx] = 1.0  # One-Hot 类别

        return image, target


# ================= 3. 训练循环 =================
if __name__ == '__main__':
    # 配置路径 (请根据你的实际路径修改)
    IMG_DIR = "datasets/val2017"
    JSON_PATH = "datasets/annotations/instances_val2017.json"

    dataset = COCOYoLoDataset(IMG_DIR, JSON_PATH)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleYOLOv1().to(device)
    criterion = YoLoLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)

    # 开始训练
    for epoch in range(10):
        model.train()
        total_loss = 0
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            targets = targets.to(device)

            predictions = model(images)
            loss = criterion(predictions, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/10] | Average Loss: {avg_loss:.4f}")






