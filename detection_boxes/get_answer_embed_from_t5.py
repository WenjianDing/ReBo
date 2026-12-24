import torch
import json
import pickle
from tqdm import tqdm
import torch.nn.functional as F
from transformers import T5TokenizerFast
from lavis.models.blip2_models.modeling_t5 import T5Config, T5ForConditionalGeneration
t5_model="/root/.cache/huggingface/hub/models--google--flan-t5-xl/snapshots/8772db7a7a11f7b08e6be7d7088f7a7fd4813bc5/"
t5_tokenizer = T5TokenizerFast.from_pretrained(t5_model, truncation_side='left')
#t5_output_tokenizer = T5TokenizerFast.from_pretrained(t5_model, truncation_side='right')
t5_config = T5Config.from_pretrained(t5_model)
t5_config.dense_act_fn = "gelu"
t5_model = T5ForConditionalGeneration.from_pretrained(
    t5_model, config=t5_config
)


def get_embedding_from_t5(text):
    input_tokens = t5_tokenizer(
        text,
        padding="longest",
        truncation=True,
        max_length=100,
        return_tensors="pt",
    )
    # output = t5_model.encoder(
    #     input_ids=input_tokens["input_ids"],
    #     attention_mask=input_tokens["attention_mask"],
    #     return_dict=True
    # )
    emb2 = t5_model.encoder.embed_tokens(input_tokens.input_ids)
    # emb = output.last_hidden_state

    # squeezed_1 = torch.squeeze(emb, dim=0)
    # avg_1 = torch.mean(squeezed_1, dim=0)
    # squeezed_2 = torch.squeeze(emb2, dim=0)
    # avg_2 = torch.mean(squeezed_2, dim=0)
    # sim = F.cosine_similarity(avg_1, avg_2, dim=0).item()
    # print('sim: ', sim)
    #print('size', emb2.size())
    return emb2


def get_answer_embed(train_data_path, answer_embed_path):
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    answer_embed_dict = {}
    count = len(train_data)
    for i in tqdm(range(count)):
        train_data_each = train_data[i]
        answer = train_data_each['answer']
        if answer not in answer_embed_dict:
            answer_input = answer.replace(".", "")
            answer_embed = get_embedding_from_t5(answer_input)
            answer_category = torch.squeeze(answer_embed, dim=0)
            avg_category = torch.mean(answer_category, dim=0)
            #print('avg_category', avg_category.size())
            avg = avg_category.detach().numpy()
            answer_embed_dict[answer] = avg

    with open(answer_embed_path, 'wb') as f2:
        pickle.dump(answer_embed_dict, f2)


if __name__ == '__main__':
    train_data_path = "/root/autodl-tmp/LAVIS/tmp/vqadg_train.json"
    answer_embed_path = "/root/autodl-tmp/LAVIS/tmp/answer_embed_dict.pkl"
    get_answer_embed(train_data_path, answer_embed_path)