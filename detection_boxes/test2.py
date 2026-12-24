import json

v7w_telling_answer_path = r"D:\work\LAVIS\detection_boxes\v7w_telling_answers.json"
with open(v7w_telling_answer_path, 'r') as f1:
    v7w_telling_answer = json.load(f1)['boxes']
total_answer = {}
for data in v7w_telling_answer:
    answer = data['name']
    if answer not in total_answer:
        total_answer[answer] = 0
        total_answer[answer] += 1
    else:
        total_answer[answer] += 1
#print(total_answer['v line'])
result = sorted(total_answer.items(), key=lambda x: x[1], reverse=True)
print('total data', len(v7w_telling_answer))
print('total answer', len(total_answer))
top_1000_result = dict(result[:1000])
top_1000_count = 0
top_1000_list = []
for data in top_1000_result:
    top_1000_list.append(data)
    count = top_1000_result[data]
    top_1000_count += count
print('top 1000 count', top_1000_count)
print('ratio', top_1000_count/len(v7w_telling_answer))
print(top_1000_result)
print(top_1000_list)
my_tuple=tuple(top_1000_list)
print(my_tuple)