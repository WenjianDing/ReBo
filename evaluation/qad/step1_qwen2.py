import json


def step1_recurrent(file, file1, file2):
    results = json.load(file)
    print(len(results))
    for i in range(len(results)):
        image_id = results[i]['image id']
        predicts = results[i]['predicted']
        gts = results[i]['ground truth']
        count = len(gts)
        #print('predicts', predicts)
        for i in range(count):
            try:
                predict = predicts[i]
                gt = gts[i]
                #print('predict', predict)
                predict_q = predict.split(';')[0][10:]
                predict_a = predict.split(';')[1][8:]
                predict_d = predict.split(';')[2][13:]

                # predict_q = predict.split(';')[0][10:]
                # if predict_q.split(' ')[0] == 'what\'s':
                #     predict_q = predict_q.replace('what\'s', 'what is')
                # if predict_q.split(' ')[0] == 'where\'s':
                #     predict_q = predict_q.replace('where\'s', 'where is')
                # predict_a = predict.split(';')[1][8:]
                # predict_d = predict.split(';')[2][13:]
                predict_id = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d) + ';;;' + str(image_id)
                # gt_q = gt.split(';')[0][11:]
                gt_q = gt.split(';')[0][10:]
                gt_a = gt.split(';')[1][8:]
                gt_d = gt.split(';')[2][13:]
                gt_id = str(gt_q) + '/' + str(gt_a) + '/' + str(gt_d) + ';;;' + str(image_id)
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
    step1_recurrent(file, file1, file2)



