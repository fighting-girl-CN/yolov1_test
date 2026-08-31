import numpy as np
import cv2 as cv
import torch
from faker.providers.color import color


class ImgTools:
    @classmethod
    def draw_bbox(cls, img, bboxes, norm=True):
        """

        :param bboxes: 形状必须是 n * 4， 格式：x, y, w, h
        :return:
        """
        # bboxes = bboxes.reshape(-1, 4)
        h, w = img.shape[:2]
        img = np.ascontiguousarray(img, dtype=np.uint8)
        if norm:
            bboxes[..., 0] *= w
            bboxes[..., 2] *= w
            bboxes[..., 1] *= h
            bboxes[..., 3] *= h


        # x,y,w,h to x1,y1,x2,y2
        bboxes_p = np.zeros_like(bboxes)
        bboxes_p[..., 0] = bboxes[..., 0] - (bboxes[..., 2] / 2)
        bboxes_p[..., 1] = bboxes[..., 1] - (bboxes[..., 3] / 2)
        bboxes_p[..., 2] = bboxes_p[..., 0] + bboxes[..., 2]
        bboxes_p[..., 3] = bboxes_p[..., 1] + bboxes[..., 3]
        # 防止越界
        bboxes_p[..., 0] = np.clip(bboxes_p[..., 0], 0, w)
        bboxes_p[..., 2] = np.clip(bboxes_p[..., 2], 0, w)
        bboxes_p[..., 1] = np.clip(bboxes_p[..., 1], 0, h)
        bboxes_p[..., 3] = np.clip(bboxes_p[..., 3], 0, h)
        bboxes_p = bboxes_p.astype(np.int32)

        for box in bboxes_p:
            cv.rectangle(img, (box[0], box[1]), (box[2], box[3]), color=(0, 255, 0), thickness=3)

        cv.imshow('qq', img), cv.waitKeyEx(), cv.destroyAllWindows()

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