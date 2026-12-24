import json
import os


def eval_accuracy(base_data_path):
    total_count = 0
    correct_count = 0
    for i in range(10):
        # total_count = 0
        # correct_count = 0
        data_path = base_data_path + str(i)
        file_name = os.listdir(data_path)[0]
        file_path = data_path + '/' + file_name
        with open(file_path, 'r') as f1:
            data = json.load(f1)
        for each_data in data:
            try:
                gt = each_data['gt']
                predict = each_data['predict'].split('. ')[1]
                # print('gtr', gt)
                # print('pred', predict)
                total_count += 1
                if gt == predict:
                    correct_count += 1

            except:
                continue
        # print('total count ', total_count)
        # print('correct count ', correct_count)
    print('accuracy ', correct_count / total_count)







if __name__ == '__main__':
    base_data_path = "C:/Work/LAVIS/lavis/output/d_evaluation_total/visualbert/"
    eval_accuracy(base_data_path)