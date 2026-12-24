import pickle
import json
import numpy as np
from tqdm import tqdm
from PIL import Image
from scipy.special import softmax
# from detection_boxes.gradcam_loss_functions import UoT_Loss, Alpha_IoU_Loss
from gradcam_loss_functions import UoT_Loss, Alpha_IoU_Loss


def rank_1_boxes(boxes_path, combination_file, save_path):
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    boxes_rank = {}
    with open(boxes_path, 'rb') as f1:
        boxes_result = pickle.load(f1)
    with open(combination_file, 'rb') as f2:
        combination_result = pickle.load(f2)
    total_count = 0
    # print(len(boxes_result))
    for img_id in boxes_result:
        total_count += 1
        boxes_each = boxes_result[img_id]
        img_path = boxes_each['img_path']
        # image = Image.open(img_path)
        # width, height = image.size
        img_name = img_path.split('/')[-1]
        img_id = int(img_name.split('.')[0].split('_')[1])
        new_img_path = "/root/autodl-tmp/LAVIS/downloads/datasets/v7w/images/v7w_" + str(img_id) +".jpg"
        image_tmp = Image.open(new_img_path)
        width, height = image_tmp.size
        boxes_rank[img_id] = {}
        labels = boxes_each['labels']
        boxes = boxes_each['boxes']
        labels_count = len(labels)
        combination = combination_result[str(labels_count)]
        each_rank = []
        for each_comb in combination:
            zb_list = []
            each_comb_list = list(each_comb)
            one_box = boxes[each_comb_list]
            #iou = iou_calculate(zb_list).item()
            #uot = uot_calculate(zb_list, height, width)
            #score = iou/uot
            x1, y1, x2, y2 = one_box[0]
            u = (x2-x1)*(y2-y1)
            uot = u/(height*width)
            each_rank.append(uot)
        #越大越好
        #softmax_values = softmax(each_rank)
        boxes_rank[img_id] = each_rank
        if total_count % 1000 == 0:
            print(100*total_count/len(boxes_result))

    with open(save_path, 'wb') as f2:
        pickle.dump(boxes_rank, f2)



def rank_2_boxes(boxes_path, combination_file, save_path):
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    boxes_rank = {}
    with open(boxes_path, 'rb') as f1:
        boxes_result = pickle.load(f1)
    with open(combination_file, 'rb') as f2:
        combination_result = pickle.load(f2)
    total_count = 0
    # print(len(boxes_result))
    for img_id in boxes_result:
        total_count += 1
        boxes_each = boxes_result[img_id]
        img_path = boxes_each['img_path']
        # image = Image.open(img_path)
        # width, height = image.size
        img_name = img_path.split('/')[-1]
        img_id = int(img_name.split('.')[0].split('_')[1])
        new_img_path = "/root/autodl-tmp/LAVIS/downloads/datasets/v7w/images/v7w_" + str(img_id) +".jpg"
        image_tmp = Image.open(new_img_path)
        width, height = image_tmp.size
        boxes_rank[img_id] = {}
        labels = boxes_each['labels']
        boxes = boxes_each['boxes']
        labels_count = len(labels)
        combination = combination_result[str(labels_count)]
        each_iou_rank = []
        each_uot_rank = []
        for each_comb in combination:
            zb_list = []
            each_comb_list = list(each_comb)
            two_box = boxes[each_comb_list]
            for box in two_box:
                box = list(box)
                zb_list.append(box)
            #print(zb_list)
            iou = iou_calculate(zb_list).item()
            uot = uot_calculate(zb_list, height, width)
            each_iou_rank.append(iou)
            each_uot_rank.append(uot)
        each_iou_rank = softmax(each_iou_rank)
        each_uot_rank = softmax(each_uot_rank)
        each_rank = [a / b for a, b in zip(each_uot_rank, each_iou_rank)]
        #exp_values = np.exp(each_rank)
        #epsilon = 1e-8
        #softmax_values = exp_values / (np.sum(exp_values) + epsilon)
        #softmax_values = softmax(each_rank)
        boxes_rank[img_id] = each_rank
        if total_count % 1000 == 0:
            print(100*total_count/len(boxes_result))

    with open(save_path, 'wb') as f2:
        pickle.dump(boxes_rank, f2)



def rank_3_boxes(boxes_path, combination_file, save_path):
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    boxes_rank = {}
    with open(boxes_path, 'rb') as f1:
        boxes_result = pickle.load(f1)
    with open(combination_file, 'rb') as f2:
        combination_result = pickle.load(f2)
    total_count = 0
    # print(len(boxes_result))
    for img_id in boxes_result:
        total_count += 1
        boxes_each = boxes_result[img_id]
        img_path = boxes_each['img_path']
        # image = Image.open(img_path)
        # width, height = image.size
        img_name = img_path.split('/')[-1]
        img_id = int(img_name.split('.')[0].split('_')[1])
        #new_img_path = "/root/autodl-tmp/LAVIS/downloads/datasets/v7w/images/v7w_" + str(img_id) +".jpg"
        new_img_path = "D:/work/datasets/v7w/images/v7w_" + str(img_id) +".jpg"
        image_tmp = Image.open(new_img_path)
        width, height = image_tmp.size
        boxes_rank[img_id] = {}
        labels = boxes_each['labels']
        boxes = boxes_each['boxes']
        labels_count = len(labels)
        combination = combination_result[str(labels_count)]
        # if labels_count == 1:
        #     boxes_rank[img_id] = [0]
        # elif labels_count == 2:
        #     boxes_rank[img_id] = [0, 0]
        # else:
        #     each_rank = []
        #     for each_comb in combination:
        #         zb_list = []
        #         each_comb_list = list(each_comb)
        #         three_box = boxes[each_comb_list]
        #         for box in three_box:
        #             box = list(box)
        #             zb_list.append(box)
        #         #print(zb_list)
        #         iou = iou_calculate(zb_list).item()
        #         uot = uot_calculate(zb_list, height, width)
        #         score = iou/uot
        #         each_rank.append(score)
        #     exp_values = np.exp(each_rank)
        #     softmax_values = exp_values / np.sum(exp_values)
        #     boxes_rank[img_id] = softmax_values
        each_iou_rank = []
        each_uot_rank = []
        for each_comb in combination:
            zb_list = []
            each_comb_list = list(each_comb)
            three_box = boxes[each_comb_list]
            for box in three_box:
                box = list(box)
                zb_list.append(box)
            #print(zb_list)
            iou = iou_calculate(zb_list).item()
            uot = uot_calculate(zb_list, height, width)
            each_iou_rank.append(iou)
            each_uot_rank.append(uot)
        each_iou_rank = softmax(each_iou_rank)
        each_uot_rank = softmax(each_uot_rank)
        each_rank = [a / b for a, b in zip(each_uot_rank, each_iou_rank)]
        #print('img id', img_id)
        #print('rank', each_rank)
        #sorted_rank = sorted(each_rank,reverse=True)
        #print('sorted rank', sorted_rank)
        #print('min', sorted_rank[-1])
        #print('max', sorted_rank[0])
        #exp_values = np.exp(each_rank)
        #epsilon = 1e-8
        #softmax_values = exp_values / (np.sum(exp_values) + epsilon)

        #softmax_values = softmax(sorted_rank)
        #softmax_values = softmax(sorted_rank[:9])
        #sorted_softmax = sorted(softmax_values, reverse=True)
        #print('softmax', softmax_values)
        #print('softmax min', softmax_values[-1])
        #print('softmax max', softmax_values[0])
        boxes_rank[img_id] = each_rank
        if total_count % 1000 == 0:
            print(100*total_count/len(boxes_result))

    with open(save_path, 'wb') as f2:
        pickle.dump(boxes_rank, f2)


if __name__ == '__main__':
    #训练的时候有几个QAD计算loss,就选box几
    boxes_path = r"D:\work\LAVIS\detection_boxes\results_top9.pkl"
    combination_file = r"D:\work\LAVIS\detection_boxes\combination\combination_3.pkl"
    save_path = r"D:\work\LAVIS\detection_boxes\combination\boxes_rank_3.pkl"

    # boxes_path = "/root/autodl-tmp/LAVIS/tmp2/results_top9.pkl"
    # combination_1_path = "/root/autodl-tmp/LAVIS/tmp2/combination_1.pkl"
    # save_1_path = "/root/autodl-tmp/LAVIS/tmp2/boxes_rank_1.pkl"
    # combination_2_path = "/root/autodl-tmp/LAVIS/tmp2/combination_2.pkl"
    # save_2_path = "/root/autodl-tmp/LAVIS/tmp2/boxes_rank_2.pkl"
    #combination_3_path = "/root/autodl-tmp/LAVIS/tmp2/combination_3.pkl"
    #save_3_path = "/root/autodl-tmp/LAVIS/tmp2/boxes_rank_3.pkl"
    #print('rank 1 processing')
    #rank_1_boxes(boxes_path, combination_1_path, save_1_path)
    #print('rank 2 processing')
    #rank_2_boxes(boxes_path, combination_2_path, save_2_path)
    #print('rank 3 processing')
    #rank_3_boxes(boxes_path, combination_3_path, save_3_path)
    rank_3_boxes(boxes_path, combination_file, save_path)