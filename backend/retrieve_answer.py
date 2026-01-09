# backend/retrieve_answer.py
import pickle
import numpy as np
import faiss
from ollama import OllamaClient

client = OllamaClient(model='llama3')  # تأكد أن llama3 محمل

# تحميل index و chunks
index = faiss.read_index('../embeddings/index.faiss')
with open('../embeddings/chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)

def get_answer(question, top_k=3):
    # توليد embedding للسؤال
    q_embed = client.embeddings(question)['embedding']
    
    # البحث في FAISS
    D, I = index.search(np.array([q_embed]).astype('float32'), top_k)
    context = "\n".join([chunks[i] for i in I[0]])
    
    # توليد الرد باستخدام llama3
    prompt = f"Answer the question using ONLY the following text. Do not hallucinate.\n\n{context}\n\nQuestion: {question}\nAnswer:"
    response = client.generate(prompt)
    return response['output'][0]['content']

# تجربة سريعة
if __name__ == "__main__":
    while True:
        q = input("Student: ")
        print("Bot:", get_answer(q))
