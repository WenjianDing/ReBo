import json


def step1_concat(file, file1, file2):
    # question+'/'+answer+'/'+distractors+' '+';;;'+id
    # question+' '+answer+' '+distractors+' '
    results = json.load(file)
    print(len(results))
    for i in range(len(results)):
    #for i in range(1000):
        image_id = results[i]['image id']
        predicts = results[i]['predicted']
        gts = results[i]['ground truth']
        predict_questions = []
        predict_answers = []
        predict_distractors = []
        gt_questions = []
        gt_answers = []
        gt_distractors = []
        try:
            # predict_parts = predicts.split("question: ")[1:]
            # gts_parts = gts.split("question: ")[1:]
            predict_parts = predicts.split("question : ")[1:]
            gts_parts = gts.split("question: ")[1:]
            for part in predict_parts:
                if part:
                    part = part.strip()
                    question = part.split("; answer :")[0].strip()
                    answer_and_distractors = part.split("; distractors :")
                    #question = part.split("; answer :")[0].strip()
                    #answer_and_distractors = part.split("; distractors :")
                    #print(answer_and_distractors)
                    answer = answer_and_distractors[0].split(":")[1].strip()
                    distractors_str = answer_and_distractors[1].strip()
                    predict_questions.append(question)
                    predict_answers.append(answer)
                    predict_distractors.append(distractors_str)
                    #print('predict_questions', predict_questions)
                    #print('predict_answers', predict_answers)
                    #print('predict_distractors', predict_distractors)
            for part in gts_parts:
                if part != ' ':
                    # 使用分号分割部分，然后使用字符串操作提取问题、答案和干扰项
                    part = part.strip()
                    question = part.split(";answer:")[0].strip()
                    answer_and_distractors = part.split(";distractors:")
                    #question = part.split("; answer :")[0].strip()
                    #answer_and_distractors = part.split("; distractors :")
                    answer = answer_and_distractors[0].split(":")[1].strip()
                    distractors_str = answer_and_distractors[1].strip()
                    gt_questions.append(question)
                    gt_answers.append(answer)
                    gt_distractors.append(distractors_str)
            for i in range(len(gt_questions)):
                predict_q = predict_questions[i]
                predict_a = predict_answers[i]
                predict_d = predict_distractors[i]
                gt_q = gt_questions[i]
                gt_a = gt_answers[i]
                gt_d = gt_distractors[i]
                predict_id = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d) + ' ;;;' + str(image_id)
                gt_id = str(gt_q) + '/' + str(gt_a) + '/' + str(gt_d) + ' ;;;' + str(image_id)
                file1.write(predict_id)
                file1.write('\n')
                file2.write(gt_id)
                file2.write('\n')
        except:
            continue

if __name__ == '__main__':
    file = open('C:/Work/LAVIS/lavis/output/BLIP/9/val_vqadg_result.json', mode='r')
    file1 = open('C:/Work/LAVIS/evaluation/separate_qad/q/sequential_qad_withid.txt', mode='w', encoding="utf-8")
    file2 = open('C:/Work/LAVIS/evaluation/separate_qad/q/reference_qad_withid.txt', mode='w', encoding="utf-8")
    step1_concat(file, file1, file2)



