import json
#data_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\result\300\0.15\0.8_generated_qa_data.json"
data_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\result\300\0.2\dwj_generated_qa_data.json"
with open(data_path, 'r') as f1:

    data = json.load(f1)
data_num = len(data)
print('data_num', data_num)
# for i in range(data_num):
#     each = data[i]
#     image = each['image']
#     question = each['question']
#     answer = each['answer']
#     img_id = image.split('_')[1].split('.')[0]
#     print(i)
#     print('img id', str(img_id))
#     print('question', question)
#     print('answer', answer)