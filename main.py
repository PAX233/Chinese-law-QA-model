import config
from data_process import data_process
from lora_finetune import lora_finetune
from lora_predict import lora_predict
from build_rag_db import build_rag_db
from predict import predict

if __name__ == "__main__":
    model_path = config.MODEL_NAME
    data_path = config.DATA_PATH
    
    texts = ["公诉机关起诉指控，被告人张某某秘密窃取他人财物，价值2210元，××数额较大，其行为已触犯《中华人民共和国刑法》××之规定，应当以××罪追究其刑事责任。建议判处被告人张某某××以下刑罚，并处罚金。"]
    # {"input": "公诉机关起诉指控，被告人张某某秘密窃取他人财物，价值2210元，××数额较大，其行为已触犯《中华人民共和国刑法》××之规定，应当以××罪追究其刑事责任。建议判处被告人张某某××以下刑罚，并处罚金。", "output": {"是否死刑": false, "有期徒刑": 2, "是否无期": false, "罪名": ["盗窃"], "罚金": 0, "犯罪嫌疑人": ["张某某"]}}
    data_process(model_path, data_path)
    lora_finetune(model_path, data_path)
    lora_predict(model_path, data_path,texts)
    build_rag_db(config.RAG_MODEL_NAME,data_path)
    predict(config.MODEL_NAME,config.DATA_PATH,config.FAISS_PATH,texts)
