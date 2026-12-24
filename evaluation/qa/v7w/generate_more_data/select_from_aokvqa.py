import json


def select_from_aokvqa(old_path, reference_path, new_path):
    new_data = []
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    with open(reference_path, 'r') as f2:
        ref_data = json.load(f2)
    old_data_count = len(old_data)
    print('old count', old_data_count)
    candidate_answer = []
    for ref_each in ref_data:
        direct_answers = ref_each['direct_answers']
        for direct_answer in direct_answers:
            if direct_answer not in candidate_answer:
                candidate_answer.append(direct_answer)
    print('candidate_answer', candidate_answer)
    print('candidate length', len(candidate_answer))
    for each_data in old_data:
        answer = each_data['answer']
        print(answer)
        if answer in candidate_answer:
            new_data.append(each_data)
    print('new count', len(new_data))
    with open(new_path, 'w') as f3:
        json.dump(new_data, f3)

if __name__ == '__main__':
    old_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\result\600\0.15\0.6_generated_qa_data.json"
    reference_path = r"C:\Work\LAVIS\aokvqa\aokvqa_v1p0_train.json"
    new_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\result\600\0.15\0.6_generated_qa_data_new.json"
    select_from_aokvqa(old_path, reference_path, new_path)