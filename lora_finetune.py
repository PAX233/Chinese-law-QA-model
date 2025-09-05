import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from transformers import TrainingArguments
from transformers import Trainer
from peft import LoraConfig, get_peft_model
import config

# def data_collator(datas) -> dict :
#     print("样本顶层键名：", datas[0].keys())  # 先看顶层有哪些键
#     print("是否有'input'键？", "input" in datas[0])  # 验证键是否存在
#     print(len(datas))
#     if("input" not in datas[0]):
#         datas.pop(0)
#     max_seq_length = -1
#     input_list = []
#     labels_list = []
#     for data in datas:
#         if(len(data["input"])>1000):
#             continue
#         max_seq_length=max(len(data["input"]),max_seq_length)
#     for data in datas:
#         ids = data["input"]
#         if len(ids) > 1000:
#             continue
#         label = data["output"]

#         ids = (max_seq_length-len(ids))*[0]+ids
#         input_list.append(torch.LongTensor(ids))
#         labels_list.append(torch.LongTensor([label]))
#     input_ids = torch.stack(input_list)
#     labels = torch.stack(labels_list)
#     return {
#         "input_ids": input_ids,
#         "labels": labels,
#     }

def data_collator(datas) -> dict :
    # print("样本顶层键名：", datas[0].keys())  # 先看顶层有哪些键
    # print("是否有'input'键？", "input" in datas[0])  # 验证键是否存在
    # print(len(datas))
    if("input" not in datas[0]):
        datas.pop(0)
    max_seq_length = -1
    input_list = []
    labels_list = []
    for data in datas:
        if(len(data["input_ids"]["input"])>1000):
            continue
        max_seq_length=max(len(data["input_ids"]["input"]),max_seq_length)
    for data in datas:
        ids = data["input_ids"]["input"]
        if len(ids) > 1000:
            continue
        label = data["input_ids"]["output"]

        ids = (max_seq_length-len(ids))*[0]+ids
        input_list.append(torch.LongTensor(ids))
        labels_list.append(torch.LongTensor([label]))
    input_ids = torch.stack(input_list)
    labels = torch.stack(labels_list)
    return {
        "input_ids": input_ids,
        "labels": labels,
    }


def lora_finetune(model_path,data_path):
    with open(os.path.join(data_path,"./accusation_id.json"), "r", encoding="utf-8") as f:
        accusation_id = json.load(f)
    model_name = model_path
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code = True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        trust_remote_code = True,
        load_in_8bit = False,
        device_map="auto",
        num_labels = len(accusation_id)
    )
    # config = AutoConfig.from_pretrained(
    #     model_name,
    #     trust_remote_code = True,
    #     device_map = "auto",
    # )
    print("原模型结构",model)

    lora_config = LoraConfig(
        r = 16,
        lora_alpha = 32,
        target_modules = ["q_proj","v_proj"],
        lora_dropout = 0.1,
        bias = "none",
    )

    training_args = TrainingArguments(
        output_dir = "./output/lora_output",
        learning_rate = 2e-4,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        num_train_epochs = 3,
        weight_decay = 0.01,
        logging_dir = "./output/lora_logs",
        logging_steps = 10,
        save_strategy="steps",
        save_steps = 30,
        fp16 = True,
        push_to_hub = False,
        report_to = "tensorboard",
        save_total_limit = 2,
    )
    # 检查核心特殊令牌ID是否一致
    # print("pad_token_id 一致吗？", model.config.pad_token_id == tokenizer.pad_token_id)
    # print("eos_token_id 一致吗？", model.config.eos_token_id == tokenizer.eos_token_id)
    # print("bos_token_id 一致吗？", model.config.bos_token_id == tokenizer.bos_token_id)
    # print(model.config.pad_token_id,tokenizer.pad_token_id)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id

    # with open(os.path.join(data_path,"data_train_token.jsonl"),'r',encoding='utf-8') as f:
    #     dataset = [json.loads(line) for line in f.readlines()]
    with open(os.path.join(data_path,"data_train_token.jsonl"),encoding="utf-8")  as f:
        dataset=[ {"input_ids":json.loads(s)} for s in f.readlines()]


    model = get_peft_model(model, lora_config)
    print("lora模型结构",model)

    for name, param in model.score.named_parameters():
        param.requires_grad = True

    trainer = Trainer(
        model = model,
        args = training_args,
        train_dataset = dataset,
        data_collator = data_collator
    )

    trainer.train()

    model.save_pretrained("./output/lora_model")

    torch.save(model.score.state_dict(),"./output/score_weights.pt")

if __name__ == "__main__":
    lora_finetune(config.MODEL_NAME,config.DATA_PATH)
