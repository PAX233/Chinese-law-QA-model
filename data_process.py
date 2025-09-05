import json
import tqdm
import os
from transformers import AutoTokenizer,AutoConfig
import config

def generate_accusation_id(input_path, output_path):
    cnt2 = 0
    cnt1 = 0

    with open(input_path, encoding="utf-8") as f:
        lines = [json.loads(line.strip()) for line in f]

    accusation_id = dict()
    for line in tqdm.tqdm(lines,desc="细数罪名id"):
        if(len(line["meta"]["accusation"]) == 1):
            cnt1 += 1
        else: 
            cnt2 += 1
        for a in line["meta"]["accusation"]:
            if a not in accusation_id:
                accusation_id[a] = len(accusation_id)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(accusation_id, f, ensure_ascii=False)
    # print(cnt1,cnt2)
    print(f"总共有{len(accusation_id)}个罪名")
    print(f"有{cnt1}个案例只有一个罪名")
    print(f"有{cnt2}个案例有多个罪名")
    return accusation_id

def standarded(lines):
    res = []
    for line in tqdm.tqdm(lines,desc="标准处理"):
        input = line["fact"]
        meta = line["meta"]
        output = {
            "是否死刑": meta["term_of_imprisonment"]["death_penalty"],
            "有期徒刑": meta["term_of_imprisonment"]["imprisonment"],
            "是否无期": meta["term_of_imprisonment"]["life_imprisonment"],
            "罪名": meta["accusation"],
            "罚金": meta["punish_of_money"],
            "犯罪嫌疑人": meta["criminals"],
        }
        res.append({
            "input": input,
            "output": output,
        })
    return res

def classified_and_tokened(lines,accusation_id,tokenizer):
    res = []
    for line in tqdm.tqdm(lines,desc="分类处理和编码"):
        input = line["input"]
        input_ids = tokenizer.encode(input,truncation=True)
        accusation = line["output"]["罪名"]
        
        if len(accusation) > 1:
            continue
                
        res.append({
            "input": input_ids,
            "output": accusation_id[accusation[0]],
        })
    return res

def data_process(model_path, data_path):
    model_name = model_path
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    accusation_id = generate_accusation_id(os.path.join(data_path,"./data_train.json"), os.path.join(data_path,"./accusation_id.json"))

    for data_type in ["train","valid"]:
        print(f"开始处理{data_type}集")
        with open(os.path.join(data_path,f"./data_{data_type}.json"),encoding="utf-8") as f:
            lines=[json.loads(line.strip()) for line in f]

        lines = standarded(lines)
        with open(os.path.join(data_path,f"./data_{data_type}_standard.jsonl"),"w",encoding="utf-8") as f:
            for line in tqdm.tqdm(lines,desc="写入"):
                f.write(json.dumps(line,ensure_ascii=False)+"\n")
        print(f"标准处理完成{data_type}集")

        lines = classified_and_tokened(lines,accusation_id,tokenizer)
        with open(os.path.join(data_path,f"./data_{data_type}_token.jsonl"),"w",encoding="utf-8") as f:
            for line in tqdm.tqdm(lines,desc="写入"):
                f.write(json.dumps(line,ensure_ascii=False)+"\n")
        print(f"分类处理和编码完成{data_type}集")

if __name__ == "__main__":
    data_process(config.MODEL_NAME, config.DATA_PATH)
