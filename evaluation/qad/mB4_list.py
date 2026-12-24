import json
from nlgeval import compute_individual_metrics


def calculate_mb4(file, file1, file2):
    results = json.load(file)
    #print(len(results))
    id_to_predicts = {}
    id_to_gts = {}
    for i in range(len(results)):
        image_id = results[i]['image id']
        id_to_predicts[image_id] = []
        id_to_gts[image_id] = []
    for i in range(len(results)):
        image_id = results[i]['image id']
        predicts = results[i]['predicted']
        gts = results[i]['ground truth']
        count = len(predicts)
        for i in range(count):
            try:
                predict = predicts[i]
                gt = gts[i]
                predict_q = predict.split(';')[0][10:]
                predict_a = predict.split(';')[1][8:]
                predict_d = predict.split(';')[2][13:]
                predict_qad = str(predict_q) + '/' + str(predict_a) + '/' + str(predict_d)
                id_to_predicts[image_id].append(predict_qad)

                gt_q = gt.split(';')[0][11:]
                gt_a = gt.split(';')[1][8:]
                gt_d = gt.split(';')[2][13:]
                gt_qad = str(gt_q) + '/' + str(gt_a) + '/' + str(gt_d)
                id_to_gts[image_id].append(gt_qad)
            except:
                continue


    #print(len(id_to_predicts))
    for img_id in id_to_predicts:
        preds = id_to_predicts[img_id]
        gts = id_to_gts[img_id]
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
            pred_ori = preds[i]
            gt_ori = gts[i]
            pred_q = pred_ori.split('/')[0]
            pred_a = pred_ori.split('/')[1]
            pred_d = pred_ori.split('/')[2]
            type = pred_q.split(' ')[0].capitalize()
            gt_q = gt_ori.split('/')[0]
            gt_a = gt_ori.split('/')[1]
            gt_d = gt_ori.split('/')[2]
            # QAD
            pred = str(pred_q) + ' ' + str(pred_a) + ' ' + str(pred_d)
            gt = str(gt_q) + ' ' + str(gt_a) + ' ' + str(gt_d)

            metrics_dict = compute_individual_metrics(gt, pred)
            score = metrics_dict['Bleu_4']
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
        qad_list = []
        for type in diff_type_dict:
            try:
                pred = diff_type_dict[type][0]
                qad_list.append(pred)
            except:
                continue
        if len(qad_list) > 1:
            for i in range(len(qad_list)):
                qad = qad_list[i]
                new_list = qad_list[:i] + qad_list[i + 1:]
                separator = ""  # 指定连接符，例如空格
                result_string = separator.join(new_list)
                file1.write(qad)
                file1.write('\n')
                file2.write(result_string)
                file2.write('\n')









if __name__ == '__main__':
    file = open('C:/Work/Work/LAVIS/lavis/output/ReCo/0/lm+rec+det/val_vqadg_result.json', mode='r')
    file1 = open('C:/work/work/LAVIS/evaluation/qad/mb4_predict.txt', mode='w', encoding="utf-8")
    file2 = open('C:/work/work/LAVIS/evaluation/qad/mb4_reference.txt', mode='w', encoding="utf-8")
    calculate_mb4(file, file1, file2)