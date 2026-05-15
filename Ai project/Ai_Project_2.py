import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Movie Dataset

data = {
    'Movie': [
        'Avengers',
        'Iron Man',
        'Thor',
        'Batman',
        'Superman',
        'Spider Man',
        'Doctor Strange'
    ],

    'Genre': [
        'action superhero sci-fi',
        'action superhero tech',
        'action superhero fantasy',
        'action dark hero',
        'action alien hero',
        'action superhero marvel',
        'magic superhero fantasy'
    ]
}

# Create DataFrame

df = pd.DataFrame(data)

# Convert text into vectors

cv = CountVectorizer()

matrix = cv.fit_transform(df['Genre'])

# Calculate similarity

similarity = cosine_similarity(matrix)

# Function for recommendation

def recommend(movie_name):

    movie_name = movie_name.lower()

    for i in range(len(df)):

        if df['Movie'][i].lower() == movie_name:

            scores = list(enumerate(similarity[i]))

            sorted_scores = sorted(
                scores,
                key=lambda x: x[1],
                reverse=True
            )

            print("\nRecommended Movies:\n")

            for movie in sorted_scores[1:4]:

                print(df['Movie'][movie[0]])

            return

    print("Movie not found!")

# User Input

movie = input("Enter Movie Name: ")

recommend(movie)