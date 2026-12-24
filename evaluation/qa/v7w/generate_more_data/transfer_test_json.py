import json


def transfer_test(old_path, new_path):
    with open(old_path, 'r') as f1:
        old_data = json.load(f1)
    new_total_data = {}
    for question_id in old_data:
        new_info = {}
        old_info = old_data[question_id]
        old_da = old_info['direct_answer']
        old_mc = old_info['multiple_choice']
        new_da = old_da.lower()[:-1]
        new_info['direct_answer'] = new_da
        new_info['multiple_choice'] = old_mc
        new_total_data[question_id] = new_info
    #print(new_total_data)
    with open(new_path, 'w') as f2:
        json.dump(new_total_data, f2)
if __name__ == '__main__':
    old_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\test_600_0.14\1.json"
    new_path = r"C:\Work\LAVIS\evaluation\qa\v7w\generate_more_data\test_upload\1.json"
    transfer_test(old_path, new_path)