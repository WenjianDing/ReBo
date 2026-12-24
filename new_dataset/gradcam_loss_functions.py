import torch
import torch.nn as nn


class IoU_Loss(nn.Module):
    def __init__(self):
        super(IoU_Loss, self).__init__()

    def forward(self, zb_list):
        total_intersection_loss = 0
        total_count = 0
        for i in range(len(zb_list)):
            for j in range(i + 1, len(zb_list)):
                rect1 = zb_list[i]
                rect2 = zb_list[j]
                total_count += 1
                intersection_loss = self.calculate_iou(rect1, rect2)
                total_intersection_loss += intersection_loss
        if total_intersection_loss == 0:
            # 任意2个rect都不相交的话，loss=0
            avg_iou = 0
        else:
            avg_iou = total_intersection_loss / total_count
        return avg_iou

    def calculate_iou(self, rect1, rect2):
        x1_1, y1_1, x2_1, y2_1 = rect1
        x1_2, y1_2, x2_2, y2_2 = rect2

        intersection_area = max(0, min(x2_1, x2_2) - max(x1_1, x1_2)) * max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
        rect1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        rect2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        try:
            iou = intersection_area / float(rect1_area + rect2_area - intersection_area)
        # 如果两个矩形框没有交，那么iou为0
        except:
            iou = 0
        return iou



class All_IoU_Loss(nn.Module):
    def __init__(self):
        super(All_IoU_Loss, self).__init__()

    def forward(self, zb_list):
        all_iou = []
        for i in range(len(zb_list)):
            for j in range(i + 1, len(zb_list)):
                rect1 = zb_list[i]
                rect2 = zb_list[j]
                iou = self.calculate_iou(rect1, rect2)
                all_iou.append(iou)
        return all_iou

    def calculate_iou(self, rect1, rect2):
        x1_1, y1_1, x2_1, y2_1 = rect1
        x1_2, y1_2, x2_2, y2_2 = rect2

        intersection_area = max(0, min(x2_1, x2_2) - max(x1_1, x1_2)) * max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
        rect1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        rect2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        try:
            iou = intersection_area / float(rect1_area + rect2_area - intersection_area)
        # 如果两个矩形框没有交，那么iou为0
        except:
            iou = 0
        return iou



class Alpha_IoU_Loss(nn.Module):
    def __init__(self):
        super(Alpha_IoU_Loss, self).__init__()

    def forward(self, zb_list):
        total_intersection_loss = 0
        total_count = 0
        for i in range(len(zb_list)):
            for j in range(i + 1, len(zb_list)):
                rect1 = zb_list[i]
                rect2 = zb_list[j]
                total_count += 1
                intersection_loss = self.calculate_alpha_iou(rect1, rect2)
                total_intersection_loss += intersection_loss
        if total_intersection_loss == 0:
            # 任意2个rect都不相交的话，loss=0
            avg_iou = 0
        else:
            avg_iou = total_intersection_loss / total_count
        return avg_iou


    def calculate_alpha_iou(self, rect1, rect2):
        alpha = 3
        eps = 1e-9
        rect1 = torch.tensor(rect1)
        rect2 = torch.tensor(rect2)
        b1_x1, b1_y1, b1_x2, b1_y2 = rect1
        b2_x1, b2_y1, b2_x2, b2_y2 = rect2

        # Intersection area
        inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
                (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

        # Union Area
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
        union = w1 * h1 + w2 * h2 - inter + eps

        # change iou into pow(iou+eps)
        # iou = inter / union
        iou = torch.pow(inter / union + eps, alpha)
        #beta = 2 * alpha
        # torch.log(iou+eps) or iou
        return iou


class Compared_Alpha_IoU_Loss(nn.Module):
    def __init__(self):
        super(Compared_Alpha_IoU_Loss, self).__init__()

    def forward(self, zb_list, zb_list_gt):
        total_intersection_loss = 0
        total_count = 0
        zero_count = 0
        l = len(zb_list)
        for i in range(l):
            rect1 = zb_list[i]
            rect2 = zb_list_gt[i]
            total_count += 1
            iou_loss = self.calculate_compared_iou(rect1, rect2)
            total_intersection_loss += iou_loss
            if iou_loss == 0:
                zero_count += 1
        if total_intersection_loss == 0:
            # 任意2个rect都不相交的话，loss=0
            avg_iou = 0

        else:
            avg_iou = total_intersection_loss / total_count
        zero_ratio = zero_count / total_count
        return avg_iou, zero_ratio


    def calculate_iou(self, rect1, rect2):
        x1_1, x2_1, y1_1, y2_1 = rect1
        x1_2, x2_2, y1_2, y2_2 = rect2

        intersection_area = max(0, min(x2_1, x2_2) - max(x1_1, x1_2)) * max(0, min(y2_1, y2_2) - max(y1_1, y1_2))
        rect1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        rect2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        try:
            iou = intersection_area / float(rect1_area + rect2_area - intersection_area)
        # 如果两个矩形框没有交，那么iou为0
        except:
            iou = 0
        return iou

    def calculate_compared_iou(self, rect1, rect2):
        alpha = 3
        eps = 1e-9
        rect1 = torch.tensor(rect1)
        rect2 = torch.tensor(rect2)
        b1_x1, b1_x2, b1_y1, b1_y2 = rect1
        b2_x1, b2_x2, b2_y1, b2_y2 = rect2

        # Intersection area
        inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
                (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

        # Union Area
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
        union = w1 * h1 + w2 * h2 - inter + eps

        # change iou into pow(iou+eps)
        # iou = inter / union
        iou = torch.pow(inter / union + eps, alpha)
        #beta = 2 * alpha
        # torch.log(iou+eps) or iou
        return iou




class Node:
    def __init__(self):
        self.l = self.r = 0
        self.cnt = self.length = 0


class SegmentTree:
    def __init__(self, nums):
        n = len(nums) - 1
        self.nums = nums
        self.tr = [Node() for _ in range(n << 2)]
        self.build(1, 0, n - 1)

    def build(self, u, l, r):
        self.tr[u].l, self.tr[u].r = l, r
        if l != r:
            mid = (l + r) >> 1
            self.build(u << 1, l, mid)
            self.build(u << 1 | 1, mid + 1, r)

    def modify(self, u, l, r, k):
        if self.tr[u].l >= l and self.tr[u].r <= r:
            self.tr[u].cnt += k
        else:
            mid = (self.tr[u].l + self.tr[u].r) >> 1
            if l <= mid:
                self.modify(u << 1, l, r, k)
            if r > mid:
                self.modify(u << 1 | 1, l, r, k)
        self.pushup(u)

    def pushup(self, u):
        if self.tr[u].cnt:
            self.tr[u].length = self.nums[self.tr[u].r + 1] - \
                self.nums[self.tr[u].l]
        elif self.tr[u].l == self.tr[u].r:
            self.tr[u].length = 0
        else:
            self.tr[u].length = self.tr[u << 1].length + \
                self.tr[u << 1 | 1].length

    @property
    def length(self):
        return self.tr[1].length


class UoT_Loss(nn.Module):
    def __init__(self):
        super(UoT_Loss, self).__init__()

    def forward(self, zb_list, height, width):
        segs = []
        alls = set()
        for x1, y1, x2, y2 in zb_list:
            #print(x1, y1, x2, y2)
            # 矩形左侧线段
            segs.append((x1, y1, y2, 1))
            # 矩形右侧线段
            segs.append((x2, y1, y2, -1))
            # 存储所有出现过的 Y 坐标
            alls.update([y1, y2])

        segs.sort()

        # Y 坐标排序，离散化
        alls = sorted(alls)
        tree = SegmentTree(alls)
        m = {v: i for i, v in enumerate(alls)}
        ans = 0
        for i, (x, y1, y2, k) in enumerate(segs):
            if i:
                # Y 坐标被覆盖的长度 乘以 相邻横坐标之差
                ans += tree.length * (x - segs[i - 1][0])
            tree.modify(1, m[y1], m[y2] - 1, k)
        uot_loss = 1 - (ans / (height * width))
        return uot_loss