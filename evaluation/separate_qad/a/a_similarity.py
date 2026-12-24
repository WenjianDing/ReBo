import json
import os
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer


def eval_similar(model, tokenizer, base_data_path):
    # total_count = 0
    # cos_sum = 0
    for i in range(10):
        total_count = 0
        cos_sum = 0
        data_path = base_data_path + str(i)
        file_name = os.listdir(data_path)[0]
        file_path = data_path + '/' + file_name
        with open(file_path, 'r') as f1:
            data = json.load(f1)
        for each_data in data:
            try:
                gt = each_data['gt']
                predict = each_data['predict']
                total_count += 1
                # if gt in predict:
                #     cos_sum += 1
                # else:
                #     texts = [gt, predict]
                #     inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
                #     with torch.no_grad():
                #         embeddings = model(**inputs, output_hidden_states=True, return_dict=True).pooler_output
                #     cosine_sim = 1 - cosine(embeddings[0], embeddings[1])
                #     cos_sum += cosine_sim
                texts = [gt, predict]
                inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
                with torch.no_grad():
                    embeddings = model(**inputs, output_hidden_states=True, return_dict=True).pooler_output
                cosine_sim = 1 - cosine(embeddings[0], embeddings[1])
                cos_sum += cosine_sim

            except:
                continue
        #print(str(i) + 'accuracy ', correct_count / total_count)
        print(str(i) + ' similar ', cos_sum / total_count)


if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained("C:/Work/simcse")
    model = AutoModel.from_pretrained("C:/Work/simcse")
    base_data_path = "C:/Work/LAVIS/lavis/output/a_evaluation/visualbert/"
    eval_similar(model, tokenizer, base_data_path)