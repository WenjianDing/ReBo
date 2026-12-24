import json
import pickle
from tqdm import tqdm
from PIL import Image
from scipy.special import softmax
from gradcam_loss_functions import UoT_Loss, Alpha_IoU_Loss
from itertools import product





def generate_scores(train_path, v7w_telling_path, scores_save_path):
    # 原始列表
    #original_list1 = [0, 1]
    #original_list2 = [0, 1, 2]

    # 生成所有可能的组合
    #combinations_list1 = list(product(original_list1, repeat=len(original_list1)))
    #comb2 = [list(i) for i in combinations_list1]
    #combinations_list2 = list(product(original_list2, repeat=len(original_list2)))
    #comb3 = [list(i) for i in combinations_list2]
    #comb2 = [[0, 0], [0, 1], [1, 1]]
    # comb2 = [[0, 1], [1, 1], [0, 0], [1, 0]]
    comb2 = [[0, 0], [0, 1], [1, 0], [1, 1]]
    comb3 = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 1], [0, 1, 1], [0, 2, 1], [0, 0, 2], [0, 1, 2], [0, 2, 2], [1, 0, 0]
             , [1, 1, 0], [1, 2, 0], [1, 0, 1], [1, 1, 1], [1, 2, 1], [1, 0, 2], [1, 1, 2], [1, 2, 2], [2, 0, 0], [2, 1, 0]
             , [2, 2, 0], [2, 0, 1], [2, 1, 1], [2, 2, 1], [2, 0, 2], [2, 1, 2], [2, 2, 2]]
    comb = [comb2, comb3]
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    with open(train_path, 'r') as f1:
        train_data = json.load(f1)
    with open(v7w_telling_path, 'r') as f2:
        v7w_telling = json.load(f2)["boxes"]
    #generate qaid2boxes
    qa2boxes = {}
    for data in v7w_telling:
        qa_id = data['qa_id']
        x_min = data['x']
        y_min = data['y']
        width = max(data['width'], 1)
        height = max(data['height'], 1)
        x_max = x_min + width
        y_max = y_min + height
        qa2boxes[qa_id] = [x_min, y_min, x_max, y_max]
    box_prob = {}
    train_data_len = len(train_data)
    print('train_data_len', train_data_len)
    for i in tqdm(range(train_data_len)):
        data = train_data[i]
        img_ids = data['img_id']
        qa_ids = data['qa_ids']
        tmp_img_path = "C:/Work/datasets/v7w/images/v7w_" + str(img_ids) +".jpg"
        image_tmp = Image.open(tmp_img_path)
        img_width, img_height = image_tmp.size
        count = len(qa_ids)
        qa_ids_key = tuple(qa_ids)
        comb_this = comb[(count-2)]
        #print('qa_ids', qa_ids)
        each_iou = []
        each_uot = []
        for each_comb in comb_this:
            zb_list = []
            #print('comb', each_comb)
            new_qa_ids = [qa_ids[index] for index in each_comb]
            #print('new qa id', new_qa_ids)
            for qa_id in new_qa_ids:
                boxes = qa2boxes[qa_id]
                zb_list.append(boxes)
            #print('zb list', zb_list)
            iou = iou_calculate(zb_list).item()
            uot = uot_calculate(zb_list, img_height, img_width)
            #print('iou', iou)
            #print('uot', uot)
            each_iou.append(iou)
            each_uot.append(uot)
        #print('iou list', each_iou)
        #print('uot list', each_uot)
        #each_rank_ori = [a / b for a, b in zip(each_uot, each_iou)]
        #print('each rank ori', each_rank_ori)
        each_iou = softmax(each_iou)
        each_uot = softmax(each_uot)
        #print('softmax iou list', each_iou)
        #print('softmax uot list', each_uot)
        each_rank = [a / b for a, b in zip(each_uot, each_iou)]
        #print('each rank', each_rank)
        box_prob[qa_ids_key] = each_rank
    with open(scores_save_path, 'wb') as f3:
        pickle.dump(box_prob, f3)


if __name__ == '__main__':
    train_path = r"C:\Work\LAVIS\new_dataset\new_dataset\vqadg_train_slice.json"
    #train_path = r"C:\Work\LAVIS\new_dataset\new_dataset\total_for_vqav2\vqadg_slice.json"
    v7w_telling_path = r"C:\Work\LAVIS\new_dataset\v7w_telling_answers.json"
    #score: iou uot without softmax, score2: iou, uot with softmax
    #两种情况下uot/iou都没有softmax!!!
    scores_save_path = r"C:\Work\LAVIS\new_dataset\scores2.pkl"
    generate_scores(train_path, v7w_telling_path, scores_save_path)