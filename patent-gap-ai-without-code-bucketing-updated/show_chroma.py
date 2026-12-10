from memory import chromaDb

col = chromaDb.collection()
print("Total items:", col.count())

data = col.get(limit=5, include=["documents", "metadatas", "embeddings"])
for i, id_ in enumerate(data["ids"]):
    print("\nID       :", id_)
    print("Metadata :", data["metadatas"][i])
    print("Text     :", data["documents"][i][:100], "...")
    print("Vector   :", len(data["embeddings"][i]), "numbers, starting", [round(float(x), 3) for x in data["embeddings"][i][:5]])
