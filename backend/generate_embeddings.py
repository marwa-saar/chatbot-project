import os
import pickle
from PyPDF2 import PdfReader
import ollama               # نستخدم embed من Ollama
import faiss
import numpy as np
from tqdm import tqdm

# ----------------------------
# إعدادات المسارات والنموذج
# ----------------------------
DATA_DIR = "data"                # مجلد الملفات
EMBEDDINGS_FILE = "embeddings.pkl"
FAISS_INDEX_FILE = "faiss_index.bin"
EMBED_MODEL = "nomic-embed-text"  # نموذج مخصص للـ embeddings
CHUNK_SIZE = 500                 # حجم كل chunk من النص

# ----------------------------
# دوال مساعدة
# ----------------------------
def split_text(text, chunk_size=CHUNK_SIZE):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def create_embeddings_and_index():
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print("❌ لا توجد ملفات PDF في مجلد data")
        return None, None

    embeddings_data = []
    vectors = []

    for pdf_file in pdf_files:
        file_path = os.path.join(DATA_DIR, pdf_file)
        print(f"\n📄 معالجة {pdf_file} ...")
        try:
            reader = PdfReader(file_path)
            text = "".join([page.extract_text() + "\n" for page in reader.pages])
            chunks = split_text(text)
            print(f"✅ انتهى معالجة {pdf_file} → {len(chunks)} chunks")

            for idx, chunk in enumerate(tqdm(chunks, desc=f"إنشاء embeddings لـ {pdf_file}")):
                try:
                    # 👇 إنشاء embedding باستخدام ollama.embed
                    resp = ollama.embed(model=EMBED_MODEL, input=chunk)
                    vector = np.array(resp["embeddings"][0], dtype=np.float32)

                    vectors.append(vector)
                    embeddings_data.append({
                        "file": pdf_file,
                        "chunk_id": idx,
                        "text": chunk,
                        "embedding": vector
                    })

                except Exception as e:
                    print(f"❌ خطأ في chunk {idx}: {e}")

        except Exception as e:
            print(f"❌ خطأ أثناء معالجة {pdf_file}: {e}")

    # حفظ embeddings
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(embeddings_data, f)

    # إنشاء FAISS index
    if vectors:
        dim = vectors[0].shape[0]
        index = faiss.IndexFlatL2(dim)
        index.add(np.vstack(vectors))
        faiss.write_index(index, FAISS_INDEX_FILE)
        print(f"\n🎉 تم إنشاء FAISS index وحفظه في {FAISS_INDEX_FILE}")
        print(f"\n🎉 تم الانتهاء! {len(embeddings_data)} embeddings تم حفظها في {EMBEDDINGS_FILE}")
        return embeddings_data, index
    else:
        print("❌ لا توجد vectors لإنشاء FAISS index")
        return embeddings_data, None

# ----------------------------
# دالة البحث
# ----------------------------
def search(query, embeddings_data, index, top_k=3):
    try:
        resp = ollama.embed(model=EMBED_MODEL, input=query)
        query_vector = np.array(resp["embeddings"][0], dtype=np.float32).reshape(1, -1)
        distances, indices = index.search(query_vector, top_k)

        results = []
        for i in indices[0]:
            if i < len(embeddings_data):
                results.append(embeddings_data[i])
        return results
    except Exception as e:
        print(f"❌ خطأ أثناء البحث: {e}")
        return []

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    embeddings_data, index = create_embeddings_and_index()
    if embeddings_data and index:
        query = "كيف أكتب مقال بالإنجليزية؟"
        top_chunks = search(query, embeddings_data, index, top_k=3)
        for i, chunk in enumerate(top_chunks, 1):
            print(f"\n--- نتيجة {i} ---")
            print(f"ملف: {chunk['file']} | chunk {chunk['chunk_id']}")
            print(chunk["text"])
