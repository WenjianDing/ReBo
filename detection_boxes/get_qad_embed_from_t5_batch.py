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
t5_model.to('cuda')


def get_embedding_from_t5(text):
    input_tokens = t5_tokenizer(
        text,
        padding="longest",
        truncation=True,
        max_length=150,
        return_tensors="pt",
    )
    input_tokens = input_tokens.to('cuda')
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
    batch_size = 256
    # count = 25
    # batch_size = 6
    for i in tqdm(range(0, count, batch_size)):
        # 从索引 i 开始，取出 batch_size 条数据
        #batch = train_data[i:i + batch_size]
        batch = train_data[i:min(i + batch_size, count)]

        # 使用列表推导式一次性取出每条数据的["data"]
        data_values = [data["input_qad"] for data in batch]
        answer_values = [data["target"] for data in batch]
        #[bs, seq, 2048]
        qad_embed = get_embedding_from_t5(data_values).cpu()
        #[seq, 2048]
        #qad_squeeze = torch.squeeze(qad_embed, dim=0)
        #[bs, 1, 2048]
        avg_result = torch.mean(qad_embed, dim=1)
        first_result = qad_embed[:, 0, :]
        # 使用切片取前3 / 5 长度的向量
        #seq_length = qad_embed.size()[1]
        #three_five_length = int(seq_length * 3 / 5)
        #subset_tensor = qad_embed[:, :three_five_length, :]
        #three_five_avg_result = torch.mean(subset_tensor, dim=0)
        #[bs, 2048]
        avg_result = avg_result.squeeze(1)
        first_result = first_result.squeeze(1)
        batch_count = avg_result.size()[0]
        for j in range(batch_count):
            qad_to_embed = {}
            #[1, 2048]
            avg_each = avg_result[j]
            first_each = first_result[j]
            #print('avg each size', avg_each.size())
            #print('first each size', first_each.size())
            avg_each = avg_each.detach().numpy()
            first_each = first_each.detach().numpy()
            qad_to_embed["input_qad"] = data_values[j]
            qad_to_embed["target"] = answer_values[j]
            qad_to_embed["avg_embed"] = avg_each
            qad_to_embed["fl_embed"] = first_each
            total_qad_to_embed.append(qad_to_embed)


    with open(qad2cat_path, 'wb') as f2:
        pickle.dump(total_qad_to_embed, f2)


if __name__ == '__main__':
    train_data_path = "/root/autodl-tmp/LAVIS/tmp/qad_to_category.json"
    qad2cat_path = "/root/autodl-tmp/LAVIS/tmp/qad2cat_batch.pkl"
    get_qad_embed(train_data_path, qad2cat_path)