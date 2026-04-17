import requests
from surprise.model_selection import train_test_split
from surprise import Dataset, Reader, SVD
import streamlit as st
import pandas as pd

movies = pd.read_csv("movies_metadata.csv")
links = pd.read_csv("links.csv")
ratings = pd.read_csv("ratings_small.csv")

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)

ds_train, ds_test = train_test_split(data, test_size=0.2)

model = SVD(n_epochs = 10)

model.fit(ds_train)

movies = movies[movies["id"].notnull()]
movies = movies[movies["id"].astype(str).str.isnumeric()]
movies["id"] = movies["id"].astype(int)

links = links[links["tmdbId"].notnull()]
links["tmdbId"] = links["tmdbId"].astype(int)

# create the link
movie_data = links.merge(movies, left_on="tmdbId", right_on="id")

movie_map = dict(zip(movie_data["movieId"], movie_data["title"]))

#-------------------
# Recommendation Function
def rec(user_id, n =21):
    idx = ratings["movieId"].unique()
    pred = []
    for i in idx:
        pre = model.predict(user_id, i)
        pred.append((i,pre.est))
    pred = sorted(pred, key=lambda x:x[1], reverse=True)[1: n+1]
    result =[]
    for m_id, scores in pred:
        title = movie_map.get(m_id)
        if title:
            result.append(title)
    return result



#--------------------
# getting movie poster

# API_KEY

API_KEY = "API_KEY"
#--------------------
def get_poster(movie_name):
    url = f"https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={movie_name}"
    data = requests.get(url).json()
    if data['results']:
        poster_path = data['results'][0]['poster_path']
        return f"https://image.tmdb.org/t/p/w500{poster_path}"
    return "https://via.placeholder.com/200x300.png?text=No+Image"

#------------------
# UI using Streamlit
#------------------

st.title("Recommendation")

# ----------------------------
# Autocomplete the input of movie_name

user_in = st.selectbox("Enter User", ratings['userId'].unique())

#-------------------------------


# Columns
if st.button("Recommend"):
    action = rec(user_in)
    if len(action) == 0:
        st.error("Movie not found!")
    else:
        st.success("Recommendations")
        cols = st.columns(3)
        for i, movie in enumerate(action):
            with cols[i % 3]:
                st.image(get_poster(movie), use_container_width= True)
                st.write(movie)