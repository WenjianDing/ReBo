import json


def step1_concat(file, file1, file2):
    results = json.load(file)
    num = 0
    for i in range(len(results)):
        image_id = results[i]['image id']
        predicts = results[i]['predicted']
        gts = results[i]['ground truth']
        #print('predicts', predicts)
        try:
            predict_parts = predicts.split('\n\n')
            gts_parts = gts.split("question: ")[1:]

            if len(predict_parts) == len(gts_parts):
                #print('predict_parts', predict_parts)
                for j in range(len(predict_parts)):
                    predict_part = predict_parts[j]
                    gt_part = gts_parts[j]
                    gt_question = gt_part.split(";answer:")[0].strip()
                    gt_answer_and_distractors = gt_part.split(";distractors:")
                    gt_answer = gt_answer_and_distractors[0].split(":")[1].strip()
                    gt_distractors_str = gt_answer_and_distractors[1].strip()
                    gt_id = str(gt_question) + '/' + str(gt_answer) + '/' + str(gt_distractors_str) + ' ;;;' + str(
                        image_id)
                    predict_question = predict_part.split("\n")[0].strip().split('. ')[1]
                    if 'Answer' and 'Distractors' in predict_part:
                        #print('predict_part', predict_part)
                        predict_answer_and_distractors = predict_part.split('Distractors:')
                        predict_answer = predict_answer_and_distractors[0].split('Answer: ')[1].strip()
                        predict_distractors = predict_answer_and_distractors[1].strip()
                        #print('question:', predict_question)
                        #print('answer:', predict_answer)
                        #print('distractors:', predict_distractors)
                        if '-' in predict_distractors:
                            tmp_distractor_list = predict_distractors.split('- ')[1:]
                        else:
                            tmp_distractor_list = predict_distractors.split(',')
                        distractor_list = []
                        for d in tmp_distractor_list:
                            d = d.strip()
                            d = d + '.'
                            distractor_list.append(d)
                        predict_id = str(predict_question) + '/' + str(predict_answer) + '/' + str(distractor_list) + ' ;;;' + str(image_id)
                        #print(predict_id)
                    elif 'a' and 'b' and 'c' and 'd' in predict_part:
                        if 'Answer:' in predict_part:
                            predict_answer = predict_part.split('Answer: ')[1].split('. ')[1]
                            if '.' not in predict_answer:
                                predict_answer = predict_answer + '.'
                            tmp_d_part = predict_part.split('?')[1].split('Answer:')[0].split('. ')
                            d_list = []
                            for tmp in tmp_d_part:
                                tmp = tmp.strip()
                                if '\n' in tmp:
                                    tmp = tmp.split('\n')[0]
                                if len(tmp) > 5:
                                    tmp = tmp + '.'
                                    d_list.append(tmp)
                            # d_part_a = d_part.split('a. ')[1].split('b. ')[0].strip()
                            # d_part_b = d_part.split('b. ')[1].split('c. ')[0].strip()
                            # d_part_c = d_part.split('c. ')[1].split('d. ')[0].strip()
                            # d_part_d = d_part.split('d. ')[1].split('Answer: ')[0].strip()
                            #d_list = [d_part_a, d_part_b, d_part_c, d_part_d]
                            d_list.remove(str(predict_answer))
                            predict_id = str(predict_question) + '/' + str(predict_answer) + '/' + str(
                                d_list) + ' ;;;' + str(image_id)
                            #print(predict_id)
                    file1.write(predict_id)
                    file1.write('\n')
                    file2.write(gt_id)
                    file2.write('\n')




        except:
            continue



if __name__ == '__main__':
    file = open('C:/Work/LAVIS/evaluation/qad/val_vqadg_result.json', mode='r')
    file1 = open('C:/Work/LAVIS/evaluation/qad/sequential_qad_withid.txt', mode='w', encoding="utf-8")
    file2 = open('C:/Work/LAVIS/evaluation/qad/reference_qad_withid.txt', mode='w', encoding="utf-8")
    step1_concat(file, file1, file2)