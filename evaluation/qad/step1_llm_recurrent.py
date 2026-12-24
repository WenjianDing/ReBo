import json


def clean(origin_qad):
    #q: what kind of animal is in the picture?
    #a: a horse.
    #d: ['cat.', 'dog.', 'llama.']
    q_part = origin_qad.split('Question: ')[1].split('\n')[0].strip().lower()
    a_part = origin_qad.split('Answer: ')[1].split('\n')[0].strip() + '.'
    d_part = origin_qad.split('Distractors: ')[1].strip()
    d1 = d_part.split('(1)')[1].split('(2)')[0].strip().lower() + '.'
    d2 = d_part.split('(2)')[1].split('(3)')[0].strip().lower() + '.'
    d3_origin = d_part.split('(3)')[1].strip().lower()
    if '\n' in d3_origin:
        d3 = d3_origin.split('\n')[0].strip() + '.'
    else:
        d3 = d3_origin + '.'
    #print('q', q_part)
    #print('a', a_part)
    #print('d1', d1)
    #print('d2', d2)
    #print('d3', d3)
    #print('*****')
    return q_part, a_part, [d1, d2, d3]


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
        #print(origin_predicts)
        #print(1111111111)
        #print(gts)
        #print('***@@')
        for i in range(count):
            try:
                predict = origin_predicts[i]
                #print('predict', predict)
                gt = gts[i]
                #print('gt', gt)
                predict_q, predict_a, predict_d = clean(predict)
                predict_id = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d) + ';;;' + str(image_id)
                gt_q = gt.split(';')[0][11:]
                gt_a = gt.split(';')[1][8:]
                gt_d = gt.split(';')[2][13:-1]
                gt_id = str(gt_q) + '/' + str(gt_a) + '/' + str(gt_d) + ';;;' + str(image_id)
                #print(gt_id)
                count += 1
                file1.write(predict_id)
                file1.write('\n')
                file2.write(gt_id)
                file2.write('\n')
            except:
                continue
    #print('count', count)

if __name__ == '__main__':
    #file = open('C:/Work/Work/Qwen-VL/evaluation/LLM_rebo/result/recurrent_generation/llama3_eval_result.json', mode='r')
    #file = open('C:/Work/Work/Qwen-VL/evaluation/LLM_rebo/result/recurrent_generation/qwen_eval_result.json', mode='r')
    #file = open('C:/Work/Work/Qwen-VL/evaluation/LLM_rebo/result/recurrent_generation/llava15_eval_result.json', mode='r')
    file = open('C:/Work/Work/Qwen-VL/evaluation/LLM_rebo/result/recurrent_generation/llava_next_eval_result.json', mode='r')

    file1 = open('C:/Work/Work/LAVIS/evaluation/qad/sequential_qad_withid.txt', mode='w', encoding="utf-8")
    file2 = open('C:/Work/Work/LAVIS/evaluation/qad/reference_qad_withid.txt', mode='w', encoding="utf-8")
    step1_recurrent(file, file1, file2)



