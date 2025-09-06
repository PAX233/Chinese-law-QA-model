import tqdm
import json
import config
import torch
import os
from typing import List
from langchain.embeddings.base import Embeddings
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from transformers import BertModel, BertTokenizer

def accusation_json2str(data):
    accusation_list=data["罪名"]
    result="判决结果："
    result+="罪名:"+"，".join(accusation_list)+"，"
    result+="罚金:"+str(data["罚金"])+"元，"
    result+="罪犯:"+",".join(data["犯罪嫌疑人"])+"，"
    if data["是否死刑"]:
        result+="刑期：死刑"
    elif data["是否无期"]:
        result+="刑期：无期徒刑"
    else:
        result+="刑期：有期徒刑"+str(data["有期徒刑"])+"个月"
    return result


class MyEmbedding(Embeddings):
    def __init__(self,model,tokenizer,device):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        result = []
        for text in tqdm.tqdm(texts,desc='生成嵌入向量'):
            result.append(self.embed_query(text))
        return result
    def embed_query(self, text:str) -> List[float]:
        token = self.tokenizer([text], padding = True, truncation = True, return_tensors = 'pt').to(self.device)
        vector = self.model(**token)[1].tolist()[0]
        vector = self.normalize(vector)
        return vector
    def normalize(self,vector):
        ss=sum([s**2 for s in vector])**0.5
        return [round(s/ss,8) for s in vector]


def build_rag_db(rag_model_name,data_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rag_tokenizer = BertTokenizer.from_pretrained(rag_model_name)
    rag_model = BertModel.from_pretrained(rag_model_name).to(device)


    embeddings = MyEmbedding(rag_model,rag_tokenizer,device)
    with open(os.path.join(data_path,"data_train_standard.jsonl"),'r',encoding='utf-8') as f:
        lines = [json.loads(line.strip()) for line in f.readlines()]

    docs = []

    for line in lines:
        input = line["input"]
        if len(input) > 2048:
            continue

        output = accusation_json2str(line["output"])
        
        accusation_list=line["output"]["罪名"]

        for accusation in accusation_list:
            docs.append(Document(
                page_content=input,
                metadata={"result": output, "category": accusation}
            ))

    print('开始建立faiss库')
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(config.FAISS_PATH)

if __name__ == '__main__':
    build_rag_db(config.RAG_MODEL_NAME,config.DATA_PATH)