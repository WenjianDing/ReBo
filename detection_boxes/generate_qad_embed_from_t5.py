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
device = 'cuda'
t5_model.to(device)

def get_embedding_from_t5(text):
    input_tokens = t5_tokenizer(
        text,
        padding="longest",
        truncation=True,
        max_length=100,
        return_tensors="pt",
    )
    input_tokens = input_tokens.to(device)
    # output = t5_model.encoder(
    #     input_ids=input_tokens["input_ids"],
    #     attention_mask=input_tokens["attention_mask"],
    #     return_dict=True
    # )
    # emb = output.last_hidden_state
    emb2 = t5_model.encoder.embed_tokens(input_tokens.input_ids)

    return emb2


def get_qad_embed(train_data_path, qad2cat_path):
    with open(train_data_path, 'r') as f1:
        train_data = json.load(f1)
    total_qad_to_embed = []
    count = len(train_data)
    for i in tqdm(range(count)):
        qad_to_embed = {}
        train_data_each = train_data[i]
        input_qad = train_data_each["input_qad"]
        target = train_data_each["target"]
        qad_to_embed["input_qad"] = input_qad
        qad_to_embed["target"] = target
        #[1, seq, 2048]
        qad_embed = get_embedding_from_t5(input_qad)
        #[seq, 2048]
        qad_embed = qad_embed.cpu()
        qad_squeeze = torch.squeeze(qad_embed, dim=0)
        seq_length = qad_squeeze.size()[0]
        two_thirds_length = int(seq_length * 3 / 5)
        # 使用切片取前3 / 5 长度的向量
        subset_tensor = qad_squeeze[:two_thirds_length, :]
        #[1, 2048]
        avg_result = torch.mean(subset_tensor, dim=0)
        first_result = qad_squeeze[0, :]
        avg_result = avg_result.detach().numpy()
        first_result = first_result.detach().numpy()
        qad_to_embed["avg_embed"] = avg_result
        qad_to_embed["fl_embed"] = first_result
        total_qad_to_embed.append(qad_to_embed)

    with open(qad2cat_path, 'wb') as f2:
        pickle.dump(total_qad_to_embed, f2)


if __name__ == '__main__':
    train_data_path = "/root/autodl-tmp/LAVIS/tmp/qad_to_category.json"
    qad2cat_path = "/root/autodl-tmp/LAVIS/tmp/qad2cat.pkl"
    get_qad_embed(train_data_path, qad2cat_path)