import json
import random
import numpy as np
from PIL import Image
#from scipy.special import softmax
from itertools import combinations
from get_slice import get_slice_dict
from get_slice_2 import get_slice_dict_2
from gradcam_loss_functions import UoT_Loss, Alpha_IoU_Loss


def transfer_types(types):
    new_types = ''
    if len(types) > 1:
        for i in range(len(types)-1):
            type = types[i]
            new_types += '"' + type + '", '
        new_types += 'and "' + types[-1] + '" '
    else:
        new_types += types[-1] + ' '
    return new_types


def generate_true_gt_from_qa_id(img_id, qa_ids, boxes, results):
    true_gt = []
    total_labels = results[int(img_id)]['labels']
    list_labels = list(total_labels)
    for qa_id in qa_ids:
        category_id = boxes[qa_id]['category']
        category_index = list_labels.index(category_id)
        true_gt.append(category_index)
    #sorted_true_gt = sorted(true_gt)
    return true_gt



def transform_train(old_path, new_path, slice_dict):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)


    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    #id_to_qas = {}
    id_to_qaid = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        #qa = ' Q: ' + question + ' A: ' + answer + ' '

        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            #id_to_qas[img_id] = []
            id_to_qaid[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            #id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            #id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        #qas = id_to_qas[img_id]
        qa_ids = id_to_qaid[img_id]
        sliced_list = slice_dict[count]
        for slice in sliced_list:
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_count = len(slice)
            new_types = [types[i] for i in slice]
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in slice]
            #new_qas = [qas[i] for i in slice]
            new_qaids = [qa_ids[i] for i in slice]
            new_data['count'] = new_count
            new_data['qads'] = new_qads
            #new_data['qas'] = new_qas
            new_data['types'] = new_types
            new_data['qa_ids'] = new_qaids
            #true_gt = generate_true_gt_from_qa_id(img_id, new_qaids, boxes, results)
            #new_data['true_gt'] = true_gt
            #total_labels = results[int(img_id)]['labels']
            #count_labels = len(total_labels)
            #candidate_labels = [int(i) for i in total_labels]
            #new_data['candidate_labels'] = candidate_labels
            #new_data['labels_count'] = count_labels
            new_total_data.append(new_data)
            total_count += new_count
    #print(new_total_data)
    print('total training data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)


def transform_test(old_path, new_path, slice_dict):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qas = {}
    id_to_qaid = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        qa = ' Q: ' + question + ' A: ' + answer + ' '

        if img_id not in id_to_count:
            id_to_count[img_id] = 1
            id_to_types[img_id] = []
            id_to_qads[img_id] = []
            id_to_qas[img_id] = []
            id_to_qaid[img_id] = []
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
        else:
            id_to_count[img_id] += 1
            id_to_types[img_id].append(types)
            id_to_qads[img_id].append(target)
            id_to_qas[img_id].append(qa)
            id_to_qaid[img_id].append(qa_id)
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        qas = id_to_qas[img_id]
        qa_ids = id_to_qaid[img_id]
        sliced_list = slice_dict[count]
        for slice in sliced_list:
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_count = len(slice)
            new_types = [types[i] for i in slice]
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in slice]
            new_qas = [qas[i] for i in slice]
            new_qaids = [qa_ids[i] for i in slice]
            new_data['count'] = new_count
            new_data['qads'] = new_qads
            new_data['qas'] = new_qas
            new_data['types'] = new_types
            new_data['qa_ids'] = new_qaids
            new_total_data.append(new_data)
            total_count += new_count
    print('total test data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)



def transform_train_2(old_path, new_path, v7w_telling_path, threhold):
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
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

    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qa_ids = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
        img_id = str(data["img_id"])
        types = data["type"]
        question = data["question"]
        answer = data["answer"]
        multiple_choices = data["multiple_choices"]
        qa_id = data["qa_id"]
        target = ' question: ' + question + ';answer: ' + answer + ';distractors: ' + str(multiple_choices) + ' '
        #qa = ' Q: ' + question + ' A: ' + answer + ' '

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
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        qa_ids = id_to_qa_ids[img_id]
        if (count == 2) or (count == 3):
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_types = transfer_types(types)
            new_data['count'] = count
            new_data['qads'] = qads
            new_data['types'] = new_types
            new_data['qa_ids'] = qa_ids
            new_total_data.append(new_data)
            total_count += count
        else:
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_data['count'] = threhold
            tmp_img_path = "C:/Work/datasets/v7w/images/v7w_" + str(img_id) + ".jpg"
            image_tmp = Image.open(tmp_img_path)
            img_width, img_height = image_tmp.size
            l = list(np.arange(count))
            combinations_list = list(combinations(l, 3))
            each_iou = []
            each_uot = []
            for each_com in combinations_list:
                zb_list = []
                each_com_list = list(each_com)
                each_qa_id = [qa_ids[i] for i in each_com_list]
                for qa_id in each_qa_id:
                    boxes = qa2boxes[qa_id]
                    zb_list.append(boxes)
                iou = iou_calculate(zb_list).item()
                uot = uot_calculate(zb_list, img_height, img_width)
                each_iou.append(iou)
                each_uot.append(uot)
            # each_iou = softmax(each_iou)
            # each_uot = softmax(each_uot)
            each_rank = [a / b for a, b in zip(each_uot, each_iou)]
            max_index = each_rank.index(max(each_rank))
            comb_select = combinations_list[max_index]
            qa_ids_select = [qa_ids[i] for i in comb_select]
            new_types = [types[i] for i in comb_select]
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in comb_select]
            new_data['qads'] = new_qads
            new_data['types'] = new_types
            new_data['qa_ids'] = qa_ids_select
            new_total_data.append(new_data)
            total_count += threhold
    # print(new_total_data)
    print('total training data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)



def transform_test_2(old_path, new_path, v7w_telling_path, threhold):
    iou_calculate = Alpha_IoU_Loss()
    uot_calculate = UoT_Loss()
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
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

    count_old = len(old_data)
    id_to_count = {}
    id_to_types = {}
    id_to_qads = {}
    id_to_qa_ids = {}

    new_total_data = []
    for i in range(count_old):
        data = old_data[i]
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
    total_count = 0
    for img_id in id_to_qads:
        count = id_to_count[img_id]
        types = id_to_types[img_id]
        qads = id_to_qads[img_id]
        qa_ids = id_to_qa_ids[img_id]
        if (count == 2) or (count == 3):
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_types = transfer_types(types)
            new_data['count'] = count
            new_data['qads'] = qads
            new_data['types'] = new_types
            new_data['qa_ids'] = qa_ids
            new_total_data.append(new_data)
            total_count += count
        else:
            new_data = {}
            new_data['img_id'] = int(img_id)
            new_data['count'] = threhold
            tmp_img_path = "C:/Work/VL-T5/datasets/visual7w_images/images/v7w_" + str(img_id) + ".jpg"
            image_tmp = Image.open(tmp_img_path)
            img_width, img_height = image_tmp.size
            l = list(np.arange(count))
            combinations_list = list(combinations(l, 3))
            each_iou = []
            each_uot = []
            for each_com in combinations_list:
                zb_list = []
                each_com_list = list(each_com)
                each_qa_id = [qa_ids[i] for i in each_com_list]
                for qa_id in each_qa_id:
                    boxes = qa2boxes[qa_id]
                    zb_list.append(boxes)
                iou = iou_calculate(zb_list).item()
                uot = uot_calculate(zb_list, img_height, img_width)
                each_iou.append(iou)
                each_uot.append(uot)
            # each_iou = softmax(each_iou)
            # each_uot = softmax(each_uot)
            each_rank = [a / b for a, b in zip(each_uot, each_iou)]
            max_index = each_rank.index(max(each_rank))
            comb_select = combinations_list[max_index]
            qa_ids_select = [qa_ids[i] for i in comb_select]
            new_types = [types[i] for i in comb_select]
            new_types = transfer_types(new_types)
            new_qads = [qads[i] for i in comb_select]
            new_data['qads'] = new_qads
            new_data['types'] = new_types
            new_data['qa_ids'] = qa_ids_select
            new_total_data.append(new_data)
            total_count += threhold
    # print(new_total_data)
    print('total training data number', len(new_total_data))
    print(total_count)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)

if __name__ == '__main__':
    old_path_train = r"C:\Work\Work\LAVIS\new_dataset\vqadg_train_over2.json"
    old_path_test = r"C:\Work\Work\LAVIS\new_dataset\vqadg_test_over2.json"
    old_path_val = r"C:\Work\Work\LAVIS\new_dataset\vqadg_val_over2.json"

    new_path_train = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_train_slice.json"
    new_path_test = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_test_slice.json"
    new_path_val = r"C:\Work\Work\LAVIS\new_dataset\new_dataset\vqadg_val_slice.json"

    v7w_telling_path = r"C:\Work\Work\LAVIS\new_dataset\v7w_telling_answers.json"
    threhold = 3
    #slice_dict = get_slice_dict()
    # slice_dict = get_slice_dict_2()
    # print('generate vqadg slice training data for v7w')
    # transform_train(old_path_train, new_path_train, slice_dict)
    # print('generate vqadg slice testing data for v7w')
    # transform_test(old_path_test, new_path_test, slice_dict)

    print('generate selected vqadg concat training data for v7w')
    #transform_train_2(old_path_train, new_path_train, v7w_telling_path, threhold)
    print('generate selected vqadg concat testing data for v7w')
    #transform_test_2(old_path_test, new_path_test, v7w_telling_path, threhold)
    transform_test_2(old_path_val, new_path_val, v7w_telling_path, threhold)