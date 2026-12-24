import json
import numpy as np
from nlgeval import compute_individual_metrics


def calculate_mb4(predict_path, file1, file2, evaluate):
    with open(predict_path, 'r') as f1:
        predict_data = json.load(f1)
    id_to_predicts = {}
    data_length = len(predict_path)
    for i in range(data_length):
        each_data = predict_data[i]
        img_id = each_data['image id']
        id_to_predicts[img_id] = []
    for i in range(data_length):
        each_data = predict_data[i]
        img_id = each_data['image id']
        predicted = each_data['predicted']
        #predicted = each_data['ground truth']
        if isinstance(predicted, list):
            for each_qad in predicted:
                try:
                    predict_q = each_qad.split(';')[0][10:]
                    predict_a = each_qad.split(';')[1][8:]
                    predict_d = each_qad.split(';')[2][13:-1]
                    if evaluate == 'QAD':
                        predict_result = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d)
                    if evaluate == 'Q':
                        predict_result = str(predict_q)
                    if evaluate == 'A':
                        predict_result = str(predict_a)
                    if evaluate == 'D':
                        predict_result = str(predict_d)
                    id_to_predicts[img_id].append(predict_result)
                except:
                    continue
        else:
            predict_list = predicted.split('   ')
            for each_qad in predict_list:
                try:
                    #print(each_qad)
                    predict_q = each_qad.split(';')[0][10:]
                    predict_a = each_qad.split(';')[1][8:]
                    predict_d = each_qad.split(';')[2][13:]
                    if evaluate == 'QAD':
                        predict_result = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d)
                    if evaluate == 'Q':
                        predict_result = str(predict_q)
                    if evaluate == 'A':
                        predict_result = str(predict_a)
                    if evaluate == 'D':
                        predict_result = str(predict_d)
                    id_to_predicts[img_id].append(predict_result)

                except:
                    continue
    #print(id_to_predicts)
    for img_id in id_to_predicts:
        preds_list = id_to_predicts[img_id]
        if len(preds_list) > 1:
            for i in range(len(preds_list)):
                qad = preds_list[i]
                #print(preds_list)
                new_list = preds_list[:i] + preds_list[i + 1:]
                separator = " "  # 指定连接符，例如空格
                result_string = separator.join(new_list)
                #print(qad)
                file1.write(qad)
                file1.write('\n')
                file2.write(result_string)
                file2.write('\n')



def calculate_mb4_vqadg(predict_path, file1, file2, evaluate):
    file = open(predict_path, mode='r', encoding='utf-8')
    f1 = file.readlines()
    id_to_predicts = {}
    for j in range(len(f1)):
        c1 = f1[j].strip('\n')
        img_id = c1.split(';;;')[1]
        id_to_predicts[img_id] = []


    for j in range(len(f1)):
        try:
            c1 = f1[j].strip('\n')
            pred = c1.split(';;;')[0]
            img_id = c1.split(';;;')[1]
            predict_q = pred.split('/')[0]
            predict_a = pred.split('/')[1]
            predict_d = pred.split('/')[2].split(']')[0] + ']'
            if evaluate == 'QAD':
                predict_result = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d)
            if evaluate == 'Q':
                predict_result = str(predict_q)
            if evaluate == 'A':
                predict_result = str(predict_a)
            if evaluate == 'D':
                predict_result = str(predict_d)
            id_to_predicts[img_id].append(predict_result)
        except:
            continue
    #print(id_to_predicts)
    for img_id in id_to_predicts:
        preds_list = id_to_predicts[img_id]
        #print(preds_list)
        if len(preds_list) > 1:
            for i in range(len(preds_list)):
                qad = preds_list[i]
                #print(preds_list)
                new_list = preds_list[:i] + preds_list[i + 1:]
                separator = " "  # 指定连接符，例如空格
                result_string = separator.join(new_list)
                #print(qad)
                file1.write(qad)
                file1.write('\n')
                file2.write(result_string)
                file2.write('\n')


def process(d_tmp):
    d1 = d_tmp.split('(1)')[1].split('(2)')[0].strip()
    d2 = d_tmp.split('(2)')[1].split('(3)')[0].strip()
    d3 = d_tmp.split('(3)')[1].strip()
    return [d1, d2, d3]


def calculate_mb4_llm(predict_path, file1, file2, evaluate):
    with open(predict_path, 'r') as f1:
        predict_data = json.load(f1)
    id_to_predicts = {}
    data_length = len(predict_path)
    for i in range(data_length):
        each_data = predict_data[i]
        img_id = each_data['image id']
        id_to_predicts[img_id] = []
    for i in range(data_length):
        each_data = predict_data[i]
        img_id = each_data['image id']
        predicted = each_data['predicted']
        qad_count = len(each_data['ground truth'])
        if qad_count == 2:
            try:
                q1 = predicted.split('Question 1:')[1].split('\n')[0].strip()
                a1 = predicted.split('Answer 1:')[1].split('\n')[0].strip()
                d1_tmp = predicted.split('Distractors 1:')[1].split('\n\n')[0].strip()
                d1 = process(d1_tmp)
                if evaluate == 'QAD':
                    predict_result1 = str(q1) + '/' + str(a1) + '/' + str(d1)
                if evaluate == 'Q':
                    predict_result1 = str(q1)
                if evaluate == 'A':
                    predict_result1 = str(a1)
                if evaluate == 'D':
                    predict_result1 = str(d1)
                id_to_predicts[img_id].append(predict_result1)
            except:
                continue
            try:
                q2 = predicted.split('Question 2:')[1].split('\n')[0].strip()
                a2 = predicted.split('Answer 2:')[1].split('\n')[0].strip()
                d2_tmp = predicted.split('Distractors 2:')[1].strip()
                d2 = process(d2_tmp)
                if evaluate == 'QAD':
                    predict_result2 = str(q2) + '/' + str(a2) + '/' + str(d2)
                if evaluate == 'Q':
                    predict_result2 = str(q2)
                if evaluate == 'A':
                    predict_result2 = str(a2)
                if evaluate == 'D':
                    predict_result2 = str(d2)
                id_to_predicts[img_id].append(predict_result2)
            except:
                continue
        if qad_count == 3:
            try:
                q3 = predicted.split('Question 1:')[1].split('\n')[0].strip()
                a3 = predicted.split('Answer 1:')[1].split('\n')[0].strip()
                d3_tmp = predicted.split('Distractors 1:')[1].split('\n\n')[0].strip()
                d3 = process(d3_tmp)
                if evaluate == 'QAD':
                    predict_result3 = str(q3) + '/' + str(a3) + '/' + str(d3)
                if evaluate == 'Q':
                    predict_result3 = str(q3)
                if evaluate == 'A':
                    predict_result3 = str(a3)
                if evaluate == 'D':
                    predict_result3 = str(d3)
                id_to_predicts[img_id].append(predict_result3)
            except:
                continue
            try:
                q4 = predicted.split('Question 2:')[1].split('\n')[0].strip()
                a4 = predicted.split('Answer 2:')[1].split('\n')[0].strip()
                d4_tmp = predicted.split('Distractors 2:')[1].split('\n')[0].strip()
                d4 = process(d4_tmp)
                if evaluate == 'QAD':
                    predict_result4 = str(q4) + '/' + str(a4) + '/' + str(d4)
                if evaluate == 'Q':
                    predict_result4 = str(q4)
                if evaluate == 'A':
                    predict_result4 = str(a4)
                if evaluate == 'D':
                    predict_result4 = str(d4)
                id_to_predicts[img_id].append(predict_result4)
            except:
                continue
            try:
                q5 = predicted.split('Question 3:')[1].split('\n')[0].strip()
                a5 = predicted.split('Answer 3:')[1].split('\n')[0].strip()
                d5_tmp = predicted.split('Distractors 3:')[1].strip()
                d5 = process(d5_tmp)
                if evaluate == 'QAD':
                    predict_result5 = str(q5) + '/' + str(a5) + '/' + str(d5)
                if evaluate == 'Q':
                    predict_result5 = str(q5)
                if evaluate == 'A':
                    predict_result5 = str(a5)
                if evaluate == 'D':
                    predict_result5 = str(d5)
                id_to_predicts[img_id].append(predict_result5)
            except:
                continue
    print(id_to_predicts)
    for img_id in id_to_predicts:
        preds_list = id_to_predicts[img_id]
        #print(preds_list)
        if len(preds_list) > 1:
            for i in range(len(preds_list)):
                qad = preds_list[i]
                new_list = preds_list[:i] + preds_list[i + 1:]
                separator = " "  # 指定连接符，例如空格
                result_string = separator.join(new_list)
                #print(qad)
                file1.write(qad)
                file1.write('\n')
                file2.write(result_string)
                file2.write('\n')


def calculate_mb4_visualbert(predict_path, file1, file2, evaluate):
    file = open(predict_path, mode='r', encoding='utf-8')
    f1 = file.readlines()
    id_to_predicts = {}
    for j in range(len(f1)):
        c1 = f1[j].strip('\n')
        img_id = c1.split(';;;')[1]
        id_to_predicts[img_id] = []


    for j in range(len(f1)):
        try:
            c1 = f1[j].strip('\n')
            pred = c1.split(';;;')[0]
            img_id = c1.split(';;;')[1]
            #print(pred)
            predict_q = pred.split('/')[0]
            predict_a = pred.split('/')[1]
            predict_d = pred.split('/')[2].split(']')[0] + ']'
            if evaluate == 'QAD':
                predict_result = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d)
            if evaluate == 'Q':
                predict_result = str(predict_q)
            if evaluate == 'A':
                predict_result = str(predict_a)
            if evaluate == 'D':
                predict_result = str(predict_d)
            #print(predict_result)
            id_to_predicts[img_id].append(predict_result)
        except:
            continue
    #print(id_to_predicts)
    for img_id in id_to_predicts:
        preds_list = id_to_predicts[img_id]
        #print(preds_list)
        #if len(preds_list) > 3:
        #preds_list = preds_list[:3]
        if len(preds_list) > 1:
            for i in range(len(preds_list)):
                qad = preds_list[i]

                new_list = preds_list[:i] + preds_list[i + 1:]
                separator = " "  # 指定连接符，例如空格
                result_string = separator.join(new_list)
                #print(qad)
                file1.write(qad)
                file1.write('\n')
                file2.write(result_string)
                file2.write('\n')



if __name__ == '__main__':
    evaluate = 'A'
    file1 = open('C:/work/work/LAVIS/evaluation/qad/mb4_predict.txt', mode='w', encoding="utf-8")
    file2 = open('C:/work/work/LAVIS/evaluation/qad/mb4_reference.txt', mode='w', encoding="utf-8")

    #predict_path = r"C:\Work\Work\LAVIS\lavis\output\qwen\total\val_vqadg_result.json"
    #predict_path = r"C:\Work\Work\LAVIS\lavis\output\ReBo\val_vqadg_result.json"
    #calculate_mb4(predict_path, file1, file2, evaluate)

    predict_path = r"C:\Work\Work\LAVIS\lavis\output\vlt5\sequential_qad_withid.txt"
    calculate_mb4_vqadg(predict_path, file1, file2, evaluate)

    #predict_path = r"C:\Work\Work\Qwen-VL\evaluation\LLM_rebo\result\1\cogvlm2_eval_result.json"
    #calculate_mb4_llm(predict_path, file1, file2, evaluate)

    #predict_path = r"C:\Work\Work\LAVIS\lavis\output\visualbert\total_test\sequential_qad_withid.txt"
    #calculate_mb4_visualbert(predict_path, file1, file2, evaluate)