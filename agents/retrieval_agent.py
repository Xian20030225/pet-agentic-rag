import pickle
import faiss
from sentence_transformers import SentenceTransformer

INDEX_PATH = "vectorstore/pet_faiss.index"
PKL_PATH = "vectorstore/pet_records.pkl"

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

index = faiss.read_index(INDEX_PATH)

with open(PKL_PATH, "rb") as f:
    df = pickle.load(f)


def retrieve_pet_cases(query, top_k=3):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        row = df.iloc[idx]

        results.append({
            "text": row["text"],
            "condition": row["condition"],
            "record_type": row["record_type"],
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    query = input("請輸入寵物症狀：")

    results = retrieve_pet_cases(query)

    print("\n=== 檢索結果 ===\n")

    for i, item in enumerate(results, 1):

        print(f"Case {i}")
        print("Condition:", item["condition"])
        print("Similarity:", round(item["score"], 4))
        print("Text:", item["text"])
        print("-" * 50)