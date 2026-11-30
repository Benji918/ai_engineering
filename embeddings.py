import dotenv
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")




def main():
    text = "I really like this product!"
    embedding = model.encode(text)
    print(embedding)



if '__main__' == __name__:
    main()
