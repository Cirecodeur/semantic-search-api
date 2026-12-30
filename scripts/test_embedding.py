
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    print("Loading model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully!")

    query = "Je veux gérer les marchandises de mon magasin."

    documents = [
        "Logiciel de gestion commerciale",
        "Application de gestion des stocks",
        "Ordinateur portable Dell",
        "Logiciel de comptabilité",
        "Imprimante thermique",
    ]

    query_embedding = model.encode(query)
    document_embeddings = model.encode(documents)

    similarities = cos_sim(query_embedding, document_embeddings)[0]

    results = sorted(
        zip(documents, similarities),
        key=lambda item: item[1],
        reverse=True,
    )

    print("\nSearch results:")

    for document, score in results:
        print(f"{score.item():.4f} - {document}")


if __name__ == "__main__":
    main()
