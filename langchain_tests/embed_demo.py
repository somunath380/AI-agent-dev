import math
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

query = "What is the best way to travel from Paris to London?"

sentences = [
    "How should someone get between the French and English capitals?",
    "My best friend moved to London after we traveled around Paris together last summer.",
    "The Eurostar train connects the two cities in just over two hours.",
    "New York is famous for its yellow taxis and crowded subways.",
    "Bananas are rich in potassium and make a quick snack.",
]

sentence_vectors = embeddings.embed_documents(sentences)

query_vector = embeddings.embed_query(query)
print("vector length: ", len(query_vector))

ranked = sorted(
    ((cosine(query_vector, sv), s) for sv, s in zip(sentence_vectors, sentences)),
    reverse=True,
)
for score, sentence in ranked:
    print(f"{score:.4f}  {sentence}")