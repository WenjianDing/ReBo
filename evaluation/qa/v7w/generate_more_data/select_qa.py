import json
import os
from tqdm import tqdm
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def select_qa(model, tokenizer, qad_path, gt_path, new_qad_path1, new_qad_path2, new_qad_path3, new_qad_path4, new_qad_path5, new_qad_path6, new_qad_path7, new_qad_path8, new_qad_path9, new_qad_path10):
    new_data1 = []
    new_data2 = []
    new_data3 = []
    new_data4 = []
    new_data5 = []
    new_data6 = []
    new_data7 = []
    new_data8 = []
    new_data9 = []
    new_data10 = []

    imgid2q_gt = {}
    imgid2a_gt = {}
    imgid2q_pred = {}
    imgid2a_pred = {}
    count2imgid = {}
    init_count = 0
    with open(qad_path, 'r') as f1:
        total_data = json.load(f1)
    with open(gt_path, 'r') as f2:
        gt_data = json.load(f2)
    for each_qads in total_data:
        img_id = each_qads['img_id']
        if img_id not in imgid2q_gt:
            count2imgid[init_count] = img_id
            init_count += 1
            imgid2q_gt[img_id] = []
            imgid2a_gt[img_id] = []
            imgid2q_pred[img_id] = []
            imgid2a_pred[img_id] = []
    total_image_count = len(imgid2a_pred)
    print('total image count ', total_image_count)
    for each_gt in gt_data:
        img_id = each_gt['img_id']
        gt_question = each_gt['question']
        gt_answer = each_gt['answer']
        imgid2q_gt[img_id].append(gt_question)
        imgid2a_gt[img_id].append(gt_answer)

    for each_qads in total_data:
        img_id = each_qads['img_id']
        predict_qads = each_qads['predicted']
        #gt_qads = each_qads['ground truth']
        each_count = len(predict_qads)
        for i in range(each_count):
            try:
                #gt_qad = gt_qads[i]
                predict_qad = predict_qads[i]
                #print('predict_qad', predict_qad)
                predict_q = predict_qad.split(';')[0][10:].capitalize()
                predict_a = predict_qad.split(';')[1][8:].capitalize()
                #gt_q = gt_qad.split(';')[0][11:]
                #gt_a = gt_qad.split(';')[1][8:]
                #imgid2q_gt[img_id].append(gt_q)
                #imgid2a_gt[img_id].append(gt_a)
                imgid2q_pred[img_id].append(predict_q)
                imgid2a_pred[img_id].append(predict_a)
            except:
                continue
    #print('imgid2q_pred', imgid2q_pred)
    total_init_data_count = 0
    total_final_data_count1 = 0
    total_final_data_count2 = 0
    total_final_data_count3 = 0
    total_final_data_count4 = 0
    total_final_data_count5 = 0
    total_final_data_count6 = 0
    total_final_data_count7 = 0
    total_final_data_count8 = 0
    total_final_data_count9 = 0
    total_final_data_count10 = 0
    for i in tqdm(range(total_image_count)):
        img_id = count2imgid[i]
        gts_q = imgid2q_gt[img_id]
        gts_a = imgid2a_gt[img_id]
        preds_q = imgid2q_pred[img_id]
        preds_a = imgid2a_pred[img_id]
        act_count_list1 = []
        act_count_list2 = []
        act_count_list3 = []
        act_count_list4 = []
        act_count_list5 = []
        act_count_list6 = []
        act_count_list7 = []
        act_count_list8 = []
        act_count_list9 = []
        act_count_list10 = []
        image_path = 'v7w_' + str(img_id) + '.jpg'
        count_p = len(preds_q)
        count_g = len(gts_q)
        #print('count p', count_p)
        #print('count g', count_g)
        total_init_data_count += count_p
        for m in range(count_p):
            pred_q = preds_q[m]
            sim_list = []
            for n in range(count_g):
                gt_q = gts_q[n]
                texts_q = [pred_q, gt_q]
                #print('texts_q', texts_q)
                inputs_q = tokenizer(texts_q, padding=True, truncation=True, return_tensors="pt")
                inputs_q = inputs_q.to(device)
                with torch.no_grad():
                    embeddings_q = model(**inputs_q, output_hidden_states=True, return_dict=True).pooler_output
                embeddings_q = embeddings_q.cpu()
                cosine_sim_q = 1 - cosine(embeddings_q[0], embeddings_q[1])
                sim_list.append(cosine_sim_q)
            #print('length sim', len(sim_list))
            #print('sim_list', sim_list)
            if all(x < 0.4 for x in sim_list):
                act_count_list1.append(m)
            if all(x < 0.35 for x in sim_list):
                act_count_list2.append(m)
            if all(x < 0.3 for x in sim_list):
                act_count_list3.append(m)
            if all(x < 0.25 for x in sim_list):
                act_count_list4.append(m)
            if all(x < 0.2 for x in sim_list):
                act_count_list5.append(m)
            if all(x < 0.15 for x in sim_list):
                act_count_list6.append(m)
            if all(x < 0.19 for x in sim_list):
                act_count_list7.append(m)
            if all(x < 0.18 for x in sim_list):
                act_count_list8.append(m)
            if all(x < 0.17 for x in sim_list):
                act_count_list9.append(m)
            if all(x < 0.16 for x in sim_list):
                act_count_list10.append(m)
        #print(act_count_list)
        if act_count_list1 != []:
            result_q_list1 = []
            for k1 in act_count_list1:
                question1 = preds_q[k1]
                answer1 = preds_a[k1]
                if question1 not in result_q_list1:
                    qa_data1 = {}
                    qa_data1['question'] = question1
                    qa_data1['answer'] = answer1
                    qa_data1['image'] = image_path
                    qa_data1['dataset'] = 'vg'
                    result_q_list1.append(question1)
                    new_data1.append(qa_data1)
                    #print('qa_data', qa_data)
                    total_final_data_count1 += 1
        if act_count_list2 != []:
            result_q_list2 = []
            for k2 in act_count_list2:
                question2 = preds_q[k2]
                answer2 = preds_a[k2]
                if question2 not in result_q_list2:
                    qa_data2 = {}
                    qa_data2['question'] = question2
                    qa_data2['answer'] = answer2
                    qa_data2['image'] = image_path
                    qa_data2['dataset'] = 'vg'
                    result_q_list2.append(question2)
                    new_data2.append(qa_data2)
                    #print('qa_data', qa_data)
                    total_final_data_count2 += 1
        if act_count_list3 != []:
            result_q_list3 = []
            for k3 in act_count_list3:
                question3 = preds_q[k3]
                answer3 = preds_a[k3]
                if question3 not in result_q_list3:
                    qa_data3 = {}
                    qa_data3['question'] = question3
                    qa_data3['answer'] = answer3
                    qa_data3['image'] = image_path
                    qa_data3['dataset'] = 'vg'
                    result_q_list3.append(question3)
                    new_data3.append(qa_data3)
                    #print('qa_data', qa_data)
                    total_final_data_count3 += 1
        if act_count_list4 != []:
            result_q_list4 = []
            for k4 in act_count_list4:
                question4 = preds_q[k4]
                answer4 = preds_a[k4]
                if question4 not in result_q_list4:
                    qa_data4 = {}
                    qa_data4['question'] = question4
                    qa_data4['answer'] = answer4
                    qa_data4['image'] = image_path
                    qa_data4['dataset'] = 'vg'
                    result_q_list4.append(question4)
                    new_data4.append(qa_data4)
                    #print('qa_data', qa_data)
                    total_final_data_count4 += 1
        if act_count_list5 != []:
            result_q_list5 = []
            for k5 in act_count_list5:
                question5 = preds_q[k5]
                answer5 = preds_a[k5]
                if question5 not in result_q_list5:
                    qa_data5 = {}
                    qa_data5['question'] = question5
                    qa_data5['answer'] = answer5
                    qa_data5['image'] = image_path
                    qa_data5['dataset'] = 'vg'
                    result_q_list5.append(question5)
                    new_data5.append(qa_data5)
                    #print('qa_data', qa_data)
                    total_final_data_count5 += 1
        if act_count_list6 != []:
            result_q_list6 = []
            for k6 in act_count_list6:
                question6 = preds_q[k6]
                answer6 = preds_a[k6]
                if question6 not in result_q_list6:
                    qa_data6 = {}
                    qa_data6['question'] = question6
                    qa_data6['answer'] = answer6
                    qa_data6['image'] = image_path
                    qa_data6['dataset'] = 'vg'
                    result_q_list6.append(question6)
                    new_data6.append(qa_data6)
                    #print('qa_data', qa_data)
                    total_final_data_count6 += 1
        if act_count_list7 != []:
            result_q_list7 = []
            for k7 in act_count_list7:
                question7 = preds_q[k7]
                answer7 = preds_a[k7]
                if question7 not in result_q_list7:
                    qa_data7 = {}
                    qa_data7['question'] = question7
                    qa_data7['answer'] = answer7
                    qa_data7['image'] = image_path
                    qa_data7['dataset'] = 'vg'
                    result_q_list7.append(question7)
                    new_data7.append(qa_data7)
                    #print('qa_data', qa_data)
                    total_final_data_count7 += 1
        if act_count_list8 != []:
            result_q_list8 = []
            for k8 in act_count_list8:
                question8 = preds_q[k8]
                answer8 = preds_a[k8]
                if question8 not in result_q_list8:
                    qa_data8 = {}
                    qa_data8['question'] = question8
                    qa_data8['answer'] = answer8
                    qa_data8['image'] = image_path
                    qa_data8['dataset'] = 'vg'
                    result_q_list8.append(question8)
                    new_data8.append(qa_data8)
                    #print('qa_data', qa_data)
                    total_final_data_count8 += 1
        if act_count_list9 != []:
            result_q_list9 = []
            for k9 in act_count_list9:
                question9 = preds_q[k9]
                answer9 = preds_a[k9]
                if question9 not in result_q_list9:
                    qa_data9 = {}
                    qa_data9['question'] = question9
                    qa_data9['answer'] = answer9
                    qa_data9['image'] = image_path
                    qa_data9['dataset'] = 'vg'
                    result_q_list9.append(question9)
                    new_data9.append(qa_data9)
                    #print('qa_data', qa_data)
                    total_final_data_count9 += 1
        if act_count_list10 != []:
            result_q_list10 = []
            for k10 in act_count_list10:
                question10 = preds_q[k10]
                answer10 = preds_a[k10]
                if question10 not in result_q_list10:
                    qa_data10 = {}
                    qa_data10['question'] = question10
                    qa_data10['answer'] = answer10
                    qa_data10['image'] = image_path
                    qa_data10['dataset'] = 'vg'
                    result_q_list10.append(question10)
                    new_data10.append(qa_data10)
                    #print('qa_data', qa_data)
                    total_final_data_count10 += 1
    print('origin data length ', total_init_data_count)
    print('new data length1 ', len(new_data1))
    print('new data length2 ', len(new_data2))
    print('new data length3 ', len(new_data3))
    print('new data length4 ', len(new_data4))
    print('new data length5 ', len(new_data5))
    print('new data length6 ', len(new_data6))
    print('new data length7 ', len(new_data7))
    print('new data length8 ', len(new_data8))
    print('new data length9 ', len(new_data9))
    print('new data length10 ', len(new_data10))
    with open(new_qad_path1, 'w') as f2:
        json.dump(new_data1, f2)
    with open(new_qad_path2, 'w') as f3:
        json.dump(new_data2, f3)
    with open(new_qad_path3, 'w') as f4:
        json.dump(new_data3, f4)
    with open(new_qad_path4, 'w') as f5:
        json.dump(new_data4, f5)
    with open(new_qad_path5, 'w') as f6:
        json.dump(new_data5, f6)
    with open(new_qad_path6, 'w') as f7:
        json.dump(new_data6, f7)
    with open(new_qad_path7, 'w') as f8:
        json.dump(new_data7, f8)
    with open(new_qad_path8, 'w') as f9:
        json.dump(new_data8, f9)
    with open(new_qad_path9, 'w') as f10:
        json.dump(new_data9, f10)
    with open(new_qad_path10, 'w') as f11:
        json.dump(new_data10, f11)


if __name__ == '__main__':
    # the = 0.35
    # the = 0.3
    # the = 0.25
    # the = 0.2
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    device = torch.device('cuda')
    model = model.to(device)
    qad_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\new_data\val_vqadg_result.json"
    gt_path = r"C:\Work\LAVIS\evaluation\qa\v7w\vqadg_val.json"
    new_qad_path1 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data1.json"
    new_qad_path2 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data2.json"
    new_qad_path3 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data3.json"
    new_qad_path4 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data4.json"
    new_qad_path5 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data5.json"
    new_qad_path6 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data6.json"
    new_qad_path7 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data7.json"
    new_qad_path8 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data8.json"
    new_qad_path9 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data9.json"
    new_qad_path10 = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\generated_qa_data10.json"

    select_qa(model, tokenizer, qad_path, gt_path, new_qad_path1, new_qad_path2, new_qad_path3, new_qad_path4, new_qad_path5, new_qad_path6, new_qad_path7, new_qad_path8, new_qad_path9, new_qad_path10)
