import json

data_path = r"C:\Work\LAVIS\evaluation\qa\generated_qa_data.json"
with open(data_path, 'r') as f1:
    old_data = json.load(f1)
print(len(old_data))
