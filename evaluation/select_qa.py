import json


def select_qa(qad_path, qa_path):
    qa_data_list = []
    q_dict = {}
    with open(qad_path, 'r') as f1:
        for line in f1:
            qad = line.strip()
            #print('qad', qad)
            img_id = qad.split(';;;')[1]
            if img_id not in q_dict:
                q_dict[img_id] = []
    with open(qad_path, 'r') as f1:
        for line in f1:
            qad = line.strip()
            img_id = qad.split(';;;')[1]
            q = qad.split('/')[0]
            a = qad.split('/')[1]
            if q not in q_dict[img_id]:
                qa_data = {}
                q_dict[img_id].append(q)
                qa_data['question'] = q
                qa_data['answer'] = a
                leng = len(str(img_id))
                zero = 12 - leng
                result = '0' * zero + img_id
                image_path = 'test2015/COCO_test2015_' + result + '.jpg'
                qa_data['image'] = image_path
                qa_data['dataset'] = 'vg'
                qa_data_list.append(qa_data)




    with open(qa_path, 'w') as f2:
        json.dump(qa_data_list, f2)


if __name__ == '__main__':
    qad_path = r"C:\Work\LAVIS\evaluation\sequential_qad_withid.txt"
    qa_path = r"C:\Work\LAVIS\evaluation\generated_qa_data.json"
    select_qa(qad_path, qa_path)