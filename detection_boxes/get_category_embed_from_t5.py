import torch
import json
import pickle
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
    # emb = output.last_hidden_state
    emb2 = t5_model.encoder.embed_tokens(input_tokens.input_ids)

    return emb2


def get_category_embed(categoty_path, categoty_embed_path):
    with open(categoty_path, 'r') as f1:
        category_dict = json.load(f1)
    category_embed_dict = {}
    for index in category_dict:
        category = category_dict[index]
        category_embed = get_embedding_from_t5(category)
        squeezed_category = torch.squeeze(category_embed, dim=0)
        avg_category = torch.mean(squeezed_category, dim=0)
        avg = avg_category.detach().numpy()
        category_embed_dict[index] = avg
    #print(category_embed_dict)
    with open(categoty_embed_path, 'wb') as f2:
        pickle.dump(category_embed_dict, f2)


if __name__ == '__main__':
    # text1 = 'bicycle'
    # text2 = 'bike'
    # embeddings1 = get_embedding_from_t5(text1)
    # embeddings2 = get_embedding_from_t5(text2)
    # squeezed_1 = torch.squeeze(embeddings1, dim=0)
    # avg_1 = torch.mean(squeezed_1, dim=0)
    # squeezed_2 = torch.squeeze(embeddings2, dim=0)
    # avg_2 = torch.mean(squeezed_2, dim=0)
    # print(avg_1.size())
    # print(avg_2.size())
    # sim = F.cosine_similarity(avg_1, avg_2, dim=0).item()
    # print('sim', sim)
    # categoty_path = r"D:\work\LAVIS\detection_boxes\category_dict.json"
    # categoty_embed_path = r"D:\work\LAVIS\detection_boxes\category_embed_dict.json"
    categoty_path = "/root/autodl-tmp/LAVIS/tmp/category_dict.json"
    categoty_embed_path = "/root/autodl-tmp/LAVIS/tmp/category_embed_dict.pkl"
    get_category_embed(categoty_path, categoty_embed_path)