import json
import numpy as np
from nlgeval import compute_individual_metrics


def step2_best(file1, file2, file3, file4, data_path):
    f1 = file1.readlines()
    f2 = file2.readlines()
    f1_dict = {}
    f2_dict = {}
    with open(data_path) as f:
        data_dicts = json.load(f)
        for data in data_dicts:
            img_id = data['img_id']
            f1_dict[img_id] = []
            f2_dict[img_id] = []

    for j in range(len(f1)):
        try:
            c1 = f1[j].strip('\n')
            c2 = f2[j].strip('\n')
            pred = c1.split(';;;')[0]
            gt = c2.split(';;;')[0]
            img_id = c1.split(';;;')[1]
            f1_dict[int(img_id)].append(pred)
            f2_dict[int(img_id)].append(gt)
        except:
            continue

    #print(len(f1_dict))
    for img_id in f1_dict:
        preds = f1_dict[img_id]
        gts = f2_dict[img_id]
        diff_type_dict = {}
        for i in range(len(preds)):
            type = preds[i].split(' ')[0].capitalize()
            diff_type_dict[type] = []
        What_score = 0
        Where_score = 0
        Who_score = 0
        Why_score = 0
        How_score = 0
        When_score = 0
        Is_score = 0
        Do_score = 0
        None_score = 0
        Which_score = 0
        Are_score = 0
        Can_score = 0
        Could_score = 0
        Does_score = 0
        Was_score = 0
        Has_score = 0
        for i in range(len(preds)):
            #print(preds)
            pred_ori = preds[i].strip()
            gt_ori = gts[i].strip()
            #print(pred_ori)
            #print(gt_ori)
            pred_q = pred_ori.split('/')[0]
            # pred_q = pred_q.capitalize()
            pred_a = pred_ori.split('/')[1]
            pred_d = pred_ori.split('/')[2]
            # pred_d = pred_d.split(']')[0]+']'
            type = pred_q.split(' ')[0].capitalize()
            gt_q = gt_ori.split('/')[0]
            gt_a = gt_ori.split('/')[1]
            gt_d = gt_ori.split('/')[2]
            # QAD
            pred = str(pred_q) + ' ' + str(pred_a) + ' ' + str(pred_d)
            gt = str(gt_q) + ' ' + str(gt_a) + ' ' + str(gt_d)
            print(pred)
            print(gt)
            # QA
            # pred = str(pred_q) + ' ' + str(pred_a)
            # gt = str(gt_q) + ' ' + str(gt_a)
            # #Q
            # pred = str(pred_q)
            # gt = str(gt_q)
            # A
            # pred = str(pred_a)
            # gt = str(gt_a)
            # D
            # pred = str(pred_d)
            # gt = str(gt_d)

            # pred = preds[i]
            # gt = gts[i]
            # type = pred.split(' ')[0]
            metrics_dict = compute_individual_metrics(gt, pred)
            score = metrics_dict['Bleu_4']
            #print(type)
            if type == 'What':
                if score > What_score:
                    diff_type_dict[type] = [pred, gt]
                    What_score = score
            if type == 'Where':
                if score > Where_score:
                    diff_type_dict[type] = [pred, gt]
                    Where_score = score
            if type == 'When':
                if score > When_score:
                    diff_type_dict[type] = [pred, gt]
                    When_score = score
            if type == 'Who':
                if score > Who_score:
                    diff_type_dict[type] = [pred, gt]
                    Who_score = score
            if type == 'Why':
                if score > Why_score:
                    diff_type_dict[type] = [pred, gt]
                    Why_score = score
            if type == 'How':
                if score > How_score:
                    diff_type_dict[type] = [pred, gt]
                    How_score = score
            if type == 'Is':
                if score > Is_score:
                    diff_type_dict[type] = [pred, gt]
                    Is_score = score
            if type == 'None':
                if score > None_score:
                    diff_type_dict[type] = [pred, gt]
                    None_score = score
            if type == 'Which':
                if score > Which_score:
                    diff_type_dict[type] = [pred, gt]
                    Which_score = score
            if type == 'Are':
                if score > Are_score:
                    diff_type_dict[type] = [pred, gt]
                    Are_score = score
            if type == 'Can':
                if score > Can_score:
                    diff_type_dict[type] = [pred, gt]
                    Can_score = score
            if type == 'Could':
                if score > Could_score:
                    diff_type_dict[type] = [pred, gt]
                    Could_score = score
            if type == 'Does':
                if score > Does_score:
                    diff_type_dict[type] = [pred, gt]
                    Does_score = score
            if type == 'Was':
                if score > Was_score:
                    diff_type_dict[type] = [pred, gt]
                    Was_score = score
            if type == 'Has':
                if score > Has_score:
                    diff_type_dict[type] = [pred, gt]
                    Has_score = score
            if type == 'Do':
                if score > Do_score:
                    diff_type_dict[type] = [pred, gt]
                    Do_score = score
        for type in diff_type_dict:
            # print(type)
            # print(diff_type_dict[type])
            try:
                pred = diff_type_dict[type][0]
                gt = diff_type_dict[type][1]
                file3.write(pred)
                file3.write('\n')
                file4.write(gt)
                file4.write('\n')
            except:
                pass



if __name__ == '__main__':
    file1 = open('C:/Work/Work/LAVIS/evaluation/qad/sequential_qad_withid.txt', mode='r', encoding='utf-8')
    file2 = open('C:/Work/Work/LAVIS/evaluation/qad/reference_qad_withid.txt', mode='r', encoding='utf-8')
    file3 = open('C:/Work/Work/LAVIS/evaluation/qad/sequential_qad_new.txt', mode='w')
    file4 = open('C:/Work/Work/LAVIS/evaluation/qad/reference_qad_new.txt', mode='w')
    data_path = "C:/Work/Work/LAVIS/downloads/datasets/v7w/annotations/vqadg_test.json"
    #data_path = r"C:/Work/datasets/vqav2/annotations/vqav2_test.json"
    #data_path = "C:/Work/datasets/qa/vqav2/vqa_for_qad_generation.json"
    step2_best(file1, file2, file3, file4, data_path)






