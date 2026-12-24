import json


def process(count, origin_predicts):
    # [" question: q?;answer: a.;distractors: ['d1.', 'd2.', 'd3.'] "]
    predicts = []
    if count == 3:
        try:
            d1 = []
            d2 = []
            d3 = []
            qad1 = origin_predicts.split('Question 2: ')[0]
            qad2 = origin_predicts.split('Question 2: ')[1].split('Question 3: ')[0]
            qad3 = origin_predicts.split('Question 3: ')[1]

            if "\n\n" in qad1:
                qad1 = qad1.split('\n\n')[0]
                #qad1 = qad1.replace('\n\n', '')[0]
            if "\n\n" in qad2:
                qad2 = qad2.split('\n\n')[0]
                #qad2 = qad2.replace('\n\n', '')[0]
            if "\n\n" in qad3:
                qad3 = qad3.split('\n\n')[0]
                #qad3 = qad3.replace('\n\n', '')[0]
            if "Note" in qad3:
                qad3 = qad3.split('Note')[0]
            # print('qad1')
            # print(qad1)
            # print('qad2')
            # print(qad2)
            # print('qad3')
            # print(qad3)
            q1_ori = qad1.split('Question')[1].split('Answer')[0].split(': ')[1].strip().lower()
            if "\n\n" in q1_ori:
                q1 = q1_ori.split('\n\n')[0]
            else:
                q1 = q1_ori
            a1 = qad1.split('Answer')[1].split('Distractors')[0].split(': ')[1].strip().lower() + '.'
            d1_A = qad1.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
            d1_B = qad1.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
            d1_C_origin = qad1.split('(3)')[1].strip().lower()
            if 'distractors' in d1_C_origin:
                d1_C_tmp = d1_C_origin.split('distractors')[0].strip().lower()
            else:
                d1_C_tmp = d1_C_origin
            if '\n\n' in d1_C_tmp:
                d1_C = d1_C_tmp.split('\n\n')[0] + '.'
            else:
                d1_C = d1_C_tmp + '.'
            d1.append(d1_A)
            d1.append(d1_B)
            d1.append(d1_C)
            predict_qad1 = " question: " + q1 + ";answer: " + a1 + ";distractors: " + str(d1) + " "
            q2_ori = qad2.split('Answer')[0].strip().lower()
            if "\n\n" in q2_ori:
                q2 = q2_ori.split('\n\n')[0]
            else:
                q2 = q2_ori
            a2 = qad2.split('Answer')[1].split('Distractors')[0].split(': ')[1].strip().lower() + '.'
            d2_A = qad2.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
            d2_B = qad2.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
            d2_C_origin = qad2.split('(3)')[1].strip().lower()
            if 'distractors' in d2_C_origin:
                d2_C_tmp = d2_C_origin.split('distractors')[0].strip().lower()
            else:
                d2_C_tmp = d2_C_origin
            if '\n\n' in d2_C_tmp:
                d2_C = d2_C_tmp.split('\n\n')[0] + '.'
            else:
                d2_C = d2_C_tmp + '.'
            d2.append(d2_A)
            d2.append(d2_B)
            d2.append(d2_C)
            predict_qad2 = " question: " + q2 + ";answer: " + a2 + ";distractors: " + str(d2) + " "
            q3_ori = qad3.split('Answer')[0].strip().lower()
            if "\n\n" in q3_ori:
                q3 = q3_ori.split('\n\n')[0]
            else:
                q3 = q3_ori
            a3 = qad3.split('Answer')[1].split('Distractors')[0].split(': ')[1].strip().lower() + '.'
            d3_A = qad3.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
            d3_B = qad3.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
            d3_C_origin = qad3.split('(3)')[1].strip().lower()
            if 'distractors' in d3_C_origin:
                d3_C_tmp = d3_C_origin.split('distractors')[0].strip().lower()
            else:
                d3_C_tmp = d3_C_origin
            if '\n\n' in d3_C_tmp:
                d3_C = d3_C_tmp.split('\n\n')[0] + '.'
            else:
                d3_C = d3_C_tmp + '.'
            d3.append(d3_A)
            d3.append(d3_B)
            d3.append(d3_C)
            predict_qad3 = " question: " + q3 + ";answer: " + a3 + ";distractors: " + str(d3) + " "
            predicts.append(predict_qad1)
            predicts.append(predict_qad2)
            predicts.append(predict_qad3)
        except:
            #contunue
            print('333333333')
            #print(origin_predicts)
    if count == 2:
        try:
            d1 = []
            d2 = []
            qad1 = origin_predicts.split('Question 2: ')[0].strip()
            qad2 = origin_predicts.split('Question 2: ')[1].strip()
            #print(qad1)
            #print(qad2)
            #print('******')
            q1_ori = qad1.split('Question')[1].split('Answer')[0].split(': ')[1].strip().lower()
            if "\n\n" in q1_ori:
                q1 = q1_ori.split('\n\n')[0]
            else:
                q1 = q1_ori
            a1 = qad1.split('Answer')[1].split('Distractors')[0].split(': ')[1].strip().lower() + '.'
            d1_A = qad1.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
            d1_B = qad1.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
            d1_C_origin = qad1.split('(3)')[1].strip().lower()
            if 'distractors' in d1_C_origin:
                d1_C_tmp = d1_C_origin.split('distractors')[0].strip().lower()
            else:
                d1_C_tmp = d1_C_origin
            if '\n\n' in d1_C_tmp:
                d1_C = d1_C_tmp.split('\n\n')[0] + '.'
            else:
                d1_C = d1_C_tmp + '.'
            d1.append(d1_A)
            d1.append(d1_B)
            d1.append(d1_C)
            #print(d1)
            predict_qad1 = " question: " + q1 + ";answer: " + a1 + ";distractors: " + str(d1) + " "
            #print(predict_qad1)
            q2_ori = qad2.split('Answer')[0].strip().lower()
            if "\n\n" in q2_ori:
                q2 = q2_ori.split('\n\n')[0]
            else:
                q2 = q2_ori
            a2 = qad2.split('Answer')[1].split('Distractors')[0].split(': ')[1].strip().lower() + '.'
            d2_A = qad2.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
            d2_B = qad2.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
            d2_C_origin = qad2.split('(3)')[1].strip().lower()
            if 'distractors' in d2_C_origin:
                d2_C_tmp = d2_C_origin.split('distractors')[0].strip().lower()
            else:
                d2_C_tmp = d2_C_origin
            if '\n\n' in d2_C_tmp:
                d2_C = d2_C_tmp.split('\n\n')[0] + '.'
            else:
                d2_C = d2_C_tmp + '.'
            d2.append(d2_A)
            d2.append(d2_B)
            d2.append(d2_C)
            predict_qad2 = " question: " + q2 + ";answer: " + a2 + ";distractors: " + str(d2) + " "
            #print('predict_qad1', predict_qad1)
            #print('predict_qad2', predict_qad2)
            predicts.append(predict_qad1)
            predicts.append(predict_qad2)
        except:
            print('22222222222222')
            #print(origin_predicts)
    if len(predicts) == count:
        return predicts
    else:
        return None



def step1_recurrent(file, file1, file2):
    results = json.load(file)
    print(len(results))
    count = 0
    for i in range(len(results)):
        image_id = results[i]['image id']
        origin_predicts = results[i]['predicted']
        gts = results[i]['ground truth']
        count = len(gts)
        #print(image_id)
        #print(222222222)
        print(origin_predicts)
        #print(1111111111)
        #print(gts)
        print('***@@')
        for i in range(count):
            try:
                #print('origin_predicts', origin_predicts)
                if 'ASSISTANT: ' in origin_predicts:
                    origin_predicts2 = origin_predicts.split('ASSISTANT: ')[1]
                    predicts = process(count, origin_predicts2)
                elif '[/INST] ' in origin_predicts:
                    origin_predicts2 = origin_predicts.split('[/INST] ')[1]
                    predicts = process(count, origin_predicts2)
                else:
                    predicts = process(count, origin_predicts)
                #print('11111111111111111111')
                #print('predicts', predicts)
                #print('222222222222222222222222')
                predict = predicts[i]
                #print('predict', predict)
                gt = gts[i]
                #print('gt', gt)
                predict_q = predict.split(';')[0][10:]
                predict_a = predict.split(';')[1][8:]
                predict_d = predict.split(';')[2][13:]
                predict_id = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d) + ';;;' + str(image_id)
                gt_q = gt.split(';')[0][10:]
                gt_a = gt.split(';')[1][8:]
                gt_d = gt.split(';')[2][13:]
                gt_id = str(gt_q) + '/' + str(gt_a) + '/' + str(gt_d) + ';;;' + str(image_id)
                count += 1
                file1.write(predict_id)
                file1.write('\n')
                file2.write(gt_id)
                file2.write('\n')
            except:
                continue
    #print('count', count)

if __name__ == '__main__':
    #file = open('D:/Work/Qwen-VL/evaluation/rebo/result/2/qwen_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/rebo/result/2/mistral_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/rebo/result/2/llama2_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/LLM_rebo/result/3/llama3_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/LLM_rebo/result/1/llava15_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/LLM_rebo/result/2/llava_next_eval_result.json', mode='r')
    #file = open('D:/Work/Qwen-VL/evaluation/LLM_rebo/result/2/cogvlm_eval_result.json', mode='r')
    file = open('C:/Work/Work/Qwen-VL/evaluation/LLM_rebo/result/1/cogvlm2_eval_result.json', mode='r')

    file1 = open('C:/Work/Work/LAVIS/evaluation/qad/sequential_qad_withid.txt', mode='w', encoding="utf-8")
    file2 = open('C:/Work/Work/LAVIS/evaluation/qad/reference_qad_withid.txt', mode='w', encoding="utf-8")
    step1_recurrent(file, file1, file2)



