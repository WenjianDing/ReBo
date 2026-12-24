import json
import numpy as np
from itertools import combinations
from gradcam_loss_functions import All_IoU_Loss



def select_figure1(old_path_train, old_path_test, v7w_telling_path):
    all_iou_cal = All_IoU_Loss()
    with open(old_path_train, 'r') as f1:
        train_data = json.load(f1)
    with open(old_path_test, 'r') as f3:
        test_data = json.load(f3)
    with open(v7w_telling_path, 'r') as f2:
        v7w_telling_data = json.load(f2)["boxes"]
    qa2boxes = {}
    for data in v7w_telling_data:
        qa_id = data['qa_id']
        x_min = data['x']
        y_min = data['y']
        width = max(data['width'], 1)
        height = max(data['height'], 1)
        x_max = x_min + width
        y_max = y_min + height
        qa2boxes[qa_id] = [x_min, y_min, x_max, y_max]

    train_count = len(train_data)
    test_count = len(test_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qa_ids = {}

    #new_total_data = []
    for i in range(train_count):
        data = train_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_qa_ids[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qa_ids[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qa_ids[img_id].append(qa_id)
    for i in range(test_count):
        data = test_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_qa_ids[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qa_ids[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qa_ids[img_id].append(qa_id)
    num = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        qads = id_to_qads[img_id]
        qa_ids = id_to_qa_ids[img_id]
        if count >= 3:
            l = list(np.arange(count))
            combinations_list = list(combinations(l, 3))
            each_iou = []
            for each_com in combinations_list:
                zb_list = []
                each_com_list = list(each_com)
                #id = combinations_list.index(each_com)
                each_qa_id = [qa_ids[i] for i in each_com_list]
                for qa_id in each_qa_id:
                    boxes = qa2boxes[qa_id]
                    zb_list.append(boxes)
                iou_list = all_iou_cal(zb_list)
                i1, i2, i3 = sorted(iou_list, reverse=True)
                if (0.2 < i1 < 0.8) and (0.2 < i2 < 0.8) and (i3 == 0):
                    #iou_id =
                    num += 1
                    qa_ids_select = [qa_ids[i] for i in each_com_list]
                    new_qads = [qads[i] for i in each_com_list]
                    print('img id', img_id)
                    print('qa ids', qa_ids_select)
                    for qad in new_qads:
                        print('new qads', qad)
                    print('iou', iou_list)
    print('total', num)



if __name__ == '__main__':
    old_path_train = r"C:\Work\LAVIS\new_dataset\vqadg_train_over2.json"
    old_path_test = r"C:\Work\LAVIS\new_dataset\vqadg_test_over2.json"
    v7w_telling_path = r"C:\Work\LAVIS\new_dataset\v7w_telling_answers.json"
    select_figure1(old_path_train, old_path_test, v7w_telling_path)
