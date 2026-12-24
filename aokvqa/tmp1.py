import json
path1 = r"C:\Work\LAVIS\aokvqa\aokvqa_v1p0_train.json"
path2 = r"C:\Work\LAVIS\aokvqa\aokvqa_v1p0_test.json"
path3 = r"C:\Work\LAVIS\aokvqa\aokvqa_v1p0_val.json"
with open(path1, 'r') as f1:
    img_list = []
    total_data = json.load(f1)
    print('training number', len(total_data))
    for data in total_data:
        image_id = data['image_id']
        if image_id not in img_list:
            img_list.append(image_id)
    print('total image', len(set(img_list)))
with open(path2, 'r') as f1:
    total_data = json.load(f1)
    print('test number', len(total_data))
with open(path3, 'r') as f1:
    total_data = json.load(f1)
    print('val number', len(total_data))