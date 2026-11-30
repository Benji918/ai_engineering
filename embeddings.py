import dotenv
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")




def main():
    # text = "I really like this product!"
    sentences = [
        "I really like this product!",
        "This is the worst experience I've ever had.",
        "The service was okay, nothing special.",
        "I'm not sure how I feel about this.",
        "Absolutely fantastic! Exceeded my expectations.",
    ]
    embeddings = model.encode(sentences)
    print(embeddings)



if '__main__' == __name__:
    main()
