MODEL_NAME = './model/Qwen2.5-1.5B-Instruct'
RAG_MODEL_NAME = './model/bge-base-zh'
DATA_PATH = './data'
FAISS_PATH = './faiss'
OUTPUT_PATH = './output'
ONLINE_MODEL = "Qwen/Qwen2.5-32B-Instruct"
BASE_URL = "https://api.siliconflow.cn/v1"
API_KEY = "sk-wcuexahxjfmhndhwvwrjivllqmcggoxyulblqqjiywzhspgp"

from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain.embeddings.base import Embeddings
from transformers import AutoTokenizer,AutoModel
from typing import List
import tqdm
import torch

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rag_tokenizer = AutoTokenizer.from_pretrained(RAG_MODEL_NAME)
rag_model = AutoModel.from_pretrained(RAG_MODEL_NAME,use_safetensors=True).to(device)

embeddings = MyEmbedding(rag_model,rag_tokenizer,device)


class Crime(BaseModel):
    罪名: list[str] = Field(description="罪名")
    罚金:int=Field(description="罚款金额")
    犯罪嫌疑人:list[str]=Field(description="犯罪分子")
    是否死刑:bool=Field(description="是否死刑")
    有期徒刑:int=Field(description="刑期")
    是否无期:bool=Field(description="是否无期徒刑")

parser = JsonOutputParser(pydantic_object=Crime)

llm = ChatOpenAI(
    model = ONLINE_MODEL,
    base_url = BASE_URL,
    api_key = API_KEY
    )