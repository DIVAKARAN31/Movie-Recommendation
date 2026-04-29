import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Load ONLY credits dataset
credits = pd.read_csv(
    'data/tmdb_5000_credits.csv',
    engine='python',
    on_bad_lines='skip'
)

print(credits.columns)

# Convert JSON columns
def convert(text):
    L = []
    try:
        for i in ast.literal_eval(text):
            L.append(i['name'])
    except:
        pass
    return L

credits['cast'] = credits['cast'].apply(convert)

def fetch_director(text):
    L = []
    try:
        for i in ast.literal_eval(text):
            if i['job'] == 'Director':
                L.append(i['name'])
    except:
        pass
    return L

credits['crew'] = credits['crew'].apply(fetch_director)

# Combine features
credits['tags'] = credits['cast'] + credits['crew']
credits['tags'] = credits['tags'].apply(lambda x: " ".join(x))

# Vectorize
cv = CountVectorizer(max_features=2000, stop_words='english')
vectors = cv.fit_transform(credits['tags']).toarray()

# Similarity
similarity = cosine_similarity(vectors)

# Save
pickle.dump(credits[['title']], open('model/movie_list.pkl','wb'))
pickle.dump(similarity, open('model/similarity.pkl','wb'))

print("Model trained with single dataset!")