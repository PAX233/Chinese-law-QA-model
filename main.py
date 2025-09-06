import config
from data_process import data_process
from lora_finetune import lora_finetune
from lora_predict import lora_predict
from build_rag_db import build_rag_db

if __name__ == "__main__":
    model_path = config.MODEL_NAME
    data_path = config.DATA_PATH
    
    data_process(model_path, data_path)
    lora_finetune(model_path, data_path)
    lora_predict(model_path, data_path)
    build_rag_db(config.RAG_MODEL_NAME,data_path)
