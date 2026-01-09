# backend/chunk_docs.py
from PyPDF2 import PdfReader
from docx import Document
import os

def split_pdf(file_path):
    """تقسيم ملف PDF إلى نصوص كل صفحة"""
    reader = PdfReader(file_path)
    chunks = [page.extract_text() for page in reader.pages if page.extract_text()]
    return chunks

def split_docx(file_path):
    """تقسيم ملف Word إلى فقرات"""
    doc = Document(file_path)
    chunks = [p.text for p in doc.paragraphs if p.text.strip()]
    return chunks

def load_all_docs(folder=r"C:\Users\USER PC\OneDrive\Desktop\projectchat\data"):

    """تحميل كل الملفات في مجلد data وتقسيمها إلى chunks"""
    all_chunks = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.endswith('.pdf'):
            all_chunks.extend(split_pdf(path))
        elif file.endswith('.docx'):
            all_chunks.extend(split_docx(path))
        elif file.endswith('.txt'):
            with open(path, 'r', encoding='utf-8') as f:
                all_chunks.extend([line.strip() for line in f if line.strip()])
    return all_chunks

if __name__ == "__main__":
    chunks = load_all_docs()
    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks[:5]):  # عرض أول 5 chunks للتأكد
        print(f"Chunk {i+1}:\n{chunk}\n{'-'*50}")
