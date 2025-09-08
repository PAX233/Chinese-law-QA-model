import tqdm
import config
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

def lora_predict(model_path,data_path,texts):
    with open(os.path.join(data_path,"accusation_id.json"), "r", encoding="utf-8") as f:
        accusation_id = json.load(f)
    id_accusation = dict([[int(value), key] for key, value in accusation_id.items()])
    model_name = model_path
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code = True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        trust_remote_code = True,
        device_map="auto",
        num_labels = len(accusation_id)
    )
    model = PeftModel.from_pretrained(model, './output/lora_model')
    score_weights = torch.load("./output/score_weights.pt") 
    model.score.load_state_dict(score_weights)

    predicts = []
    with torch.no_grad():
        model.eval()
        for text in tqdm.tqdm(texts,desc="lora_predict"):
            tokens = tokenizer.encode(text,truncation=True,return_tensors="pt").to(model.device)
            result = model(tokens).logits
            p = torch.softmax(result,dim=-1)[0]
            index = int(torch.argmax(p))
            predict_label = id_accusation[index]
            predicts.append(predict_label)
    return predicts


if __name__ == "__main__":
    texts = ["公诉机关起诉指控，被告人张某某秘密窃取他人财物，价值2210元，××数额较大，其行为已触犯《中华人民共和国刑法》××之规定，应当以××罪追究其刑事责任。建议判处被告人张某某××以下刑罚，并处罚金。"]
    # ans = "盗窃"
    predicts = lora_predict(config.MODEL_NAME,config.DATA_PATH,texts)
    print(predicts)
