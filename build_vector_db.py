import os
import pickle
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/pet-health-symptoms-dataset.csv"
INDEX_PATH = "vectorstore/pet_faiss.index"
PKL_PATH = "vectorstore/pet_records.pkl"

os.makedirs("vectorstore", exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("資料筆數：", len(df))
print("欄位名稱：", df.columns.tolist())

df["content"] = (
    "Pet symptom description: " + df["text"].astype(str) +
    "\nCondition: " + df["condition"].astype(str) +
    "\nRecord type: " + df["record_type"].astype(str)
)

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

embeddings = model.encode(
    df["content"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)

with open(PKL_PATH, "wb") as f:
    pickle.dump(df, f)

print("向量資料庫建立完成！")
print("FAISS index saved to:", INDEX_PATH)
print("Records saved to:", PKL_PATH)