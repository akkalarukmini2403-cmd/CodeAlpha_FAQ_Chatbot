from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

questions = [
    "what is python",
    "what is ai",
    "what is machine learning",
    "what is chatbot"
]

answers = [
    "Python is a programming language.",
    "AI means Artificial Intelligence.",
    "Machine Learning helps computers learn.",
    "A chatbot responds to user questions."
]


def chatbot(user_input):

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        questions + [user_input]
    )

    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    index = similarity.argmax()

    return answers[index]


while True:

    user = input("You: ")

    if user.lower() == "exit":
        break

    print("Bot:", chatbot(user))