import json


def generate_val_train(data_path, predict_result_path):
    with open(data_path, 'r') as f1:
        data = json.load(f1)
    result = []
    for each_data in data:
        new_data = {}
        img_id = each_data['image id']
        predicted = each_data['predicted']
        qad_count = len(each_data['ground truth'])
        if qad_count == 2:
            try:
                q1 = predicted.split('Question 1:')[1].split('\n')[0].strip()
                a1 = predicted.split('Answer 1:')[1].split('\n')[0].strip()
                image_path = 'v7w_' + str(img_id) + '.jpg'
                new_data['question'] = q1
                new_data['answer'] = a1
                new_data['image'] = image_path
                new_data['dataset'] = 'vg'
                result.append(new_data)
            except:
                continue
            try:
                q2 = predicted.split('Question 2:')[1].split('\n')[0].strip()
                a2 = predicted.split('Answer 2:')[1].split('\n')[0].strip()
                new_data['question'] = q2
                new_data['answer'] = a2
                new_data['image'] = image_path
                new_data['dataset'] = 'vg'
                result.append(new_data)
            except:
                continue
        if qad_count == 3:
            try:
                q3 = predicted.split('Question 1:')[1].split('\n')[0].strip()
                a3 = predicted.split('Answer 1:')[1].split('\n')[0].strip()
                new_data['question'] = q3
                new_data['answer'] = a3
                new_data['image'] = image_path
                new_data['dataset'] = 'vg'
                result.append(new_data)
            except:
                continue
            try:
                q4 = predicted.split('Question 2:')[1].split('\n')[0].strip()
                a4 = predicted.split('Answer 2:')[1].split('\n')[0].strip()
                new_data['question'] = q4
                new_data['answer'] = a4
                new_data['image'] = image_path
                new_data['dataset'] = 'vg'
                result.append(new_data)
            except:
                continue
            try:
                q5 = predicted.split('Question 3:')[1].split('\n')[0].strip()
                a5 = predicted.split('Answer 3:')[1].split('\n')[0].strip()
                new_data['question'] = q5
                new_data['answer'] = a5
                new_data['image'] = image_path
                new_data['dataset'] = 'vg'
                result.append(new_data)
            except:
                continue

    with open(predict_result_path, 'w') as f2:
        json.dump(result, f2)


if __name__ == '__main__':
    #data_path = r"C:\Work\Work\LAVIS\lavis\output\genetated_val_data\llama3\llama3_eval_result.json"
    data_path = r"C:\Work\Work\LAVIS\lavis\output\genetated_val_data\llava15\llava15_eval_result.json"
    predict_result_path = r"C:\Work\Work\LAVIS\lavis\output\genetated_val_data\llava15\generated_qa_data.json"
    generate_val_train(data_path, predict_result_path)