import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_most_similar(query_embedding, embeddings, sentences):
    # Compute cosine similarities between the query embedding and all sentence embeddings
    cosine_scores = util.cos_sim(query_embedding, embeddings)

    # Find the index of the most similar sentence
    most_similar_idx = cosine_scores.argmax()

    # Return the most similar sentence and its similarity score
    return sentences[most_similar_idx], cosine_scores[0][most_similar_idx].item()


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = 'I had a nice day today!'
    query_embedding = model.encode([query])
    embeddings = model.encode(sentences)

    most_similar_sentence, similarity_score = find_most_similar(query_embedding, embeddings, sentences)
    print(f"Most similar sentence: '{most_similar_sentence}' with similarity score: {similarity_score}")



if '__main__' == __name__:
    main()
