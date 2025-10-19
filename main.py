import os
import pandas as pd
import streamlit as st
import requests
from typing import List, Optional
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ps = PorterStemmer()


# ___FUNCTIONS___
# stemmer function
def stem(text: str) -> str:
    """Stem each token in a text string and return the joined result.

    Args:
        text: input text to stem

    Returns:
        stemmed text
    """
    return " ".join(ps.stem(token) for token in text.split())


# To find the common values in 2 lists
def intersection(lst1: List[str], lst2: List[str]) -> List[str]:
    """Return items from lst1 that also appear in lst2, preserving lst1 order.

    This preserves order from lst1 and avoids duplicates.
    """
    set2 = set(lst2)
    seen = set()
    result: List[str] = []
    for v in lst1:
        if v in set2 and v not in seen:
            result.append(v)
            seen.add(v)
    return result


# function to find imdbId for posters
def get_tmdb_id(lst: List[str], movies_list: pd.DataFrame, links_list: pd.DataFrame) -> List[int]:
    """Map a list of movie titles to TMDB ids using the provided dataframes.

    Args:
        lst: list of movie titles
        movies_list: movies dataframe (must contain 'movieId' and 'title')
        links_list: links dataframe (must contain 'movieId' and 'tmdbId')

    Returns:
        list of tmdb ids (ints). Missing ids are skipped.
    """
    merged = movies_list.merge(links_list[['movieId', 'tmdbId']], on='movieId', how='left')
    # build a title -> tmdbId mapping for fast lookup
    title_to_tmdb = pd.Series(merged.tmdbId.values, index=merged.title).to_dict()
    result: List[int] = []
    for title in lst:
        tmdb = title_to_tmdb.get(title)
        # tmdb can be NaN; check for truthy int-like value
        try:
            if tmdb and int(tmdb) != 0:
                result.append(int(tmdb))
        except Exception:
            # skip invalid/missing ids
            continue
    return result


# function to fetch posters from tmdb
# tmdb api :- https://www.themoviedb.org/documentation/api
def fetch_poster(movie_id: int, api_key: Optional[str] = None) -> Optional[str]:
    """Fetch poster URL from TMDB for a given movie id.

    Reads API key from the provided argument or the TMDB_API_KEY environment variable.
    Returns None when poster is not available or on error.
    """
    if not api_key:
        api_key = os.getenv('TMDB_API_KEY')
    if not api_key:
        # API key not available
        return None
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        poster_path = data.get('poster_path')
        if not poster_path:
            return None
        return f"https://image.tmdb.org/t/p/w500/{poster_path}"
    except Exception:
        return None


# collaborative filtering basics : https://developers.google.com/machine-learning/recommendation/collaborative/basics
def collaborative_rec(movie: str, movie_titles: pd.DataFrame, rating_input: pd.DataFrame) -> List[str]:
    """Return a list of titles recommended by collaborative filtering for the given movie.

    Args:
        movie: title of the movie selected
        movie_titles: movies dataframe
        rating_input: ratings dataframe
    """
    rating_input = pd.merge(rating_input, movie_titles, on='movieId')
    moviemat = rating_input.pivot_table(index='userId', columns='title', values='rating')
    ratings = pd.DataFrame(rating_input.groupby('title')['rating'].mean())
    ratings['num of ratings'] = pd.DataFrame(rating_input.groupby('title')['rating'].count())
    user_ratings = moviemat[movie]

    # creating correlation series/list
    similar_list = moviemat.corrwith(user_ratings)
    corr_df = pd.DataFrame(similar_list, columns=['Correlation'])
    corr_df.dropna(inplace=True)
    corr_df = corr_df.join(ratings['num of ratings'])

    # only movies with number of ratings > 100 are finalised to prevent recommending movies with less ratings
    rst = corr_df[corr_df['num of ratings'] > 100].sort_values('Correlation', ascending=False).index
    # rst is an Index of titles
    return list(rst)


# content based filtering basics : https://developers.google.com/machine-learning/recommendation/content-based/basics
def content_based_rec(movie: str, movies: pd.DataFrame, tags: pd.DataFrame) -> List[str]:
    """Return list of movie titles similar in content to the given movie.

    Args:
        movie: title of the movie selected
        movies: movies dataframe
        tags: tags dataframe
    """
    movies = movies.merge(tags, on="movieId", how="outer")
    movies.tag = movies.tag.fillna('')
    movies['tag'] = movies['tag'] + " " + movies['genres']
    movies['tag'] = movies['tag'].str.replace('|', ' ', regex=True)
    movies = movies[['movieId', 'tag', 'title']]

    # converting tags into proper format for vectorisation
    movies['tag'] = movies.groupby(['movieId'])['tag'].transform(lambda x: ' '.join(str(v) for v in x))
    movies = movies.drop_duplicates()
    movies = movies.reset_index()
    movies['tag'] = movies['tag'].apply(lambda x: x.lower())
    movies['tag'] = movies['tag'].apply(stem)

    # applying vectorisation and cosine similarity from sklearn lib
    # to learn more : https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tag']).toarray()
    similarity = cosine_similarity(vectors)
    try:
        movie_index = movies[movies['title'] == movie].index[0]
    except IndexError:
        return []
    distances = similarity[movie_index]

    # order is lost during sorting, so we enumerate it to keep the index
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:101]
    return [movies.iloc[i[0]].title for i in movie_list]


# _______________________________________________________________________________________________________________


# input
movies = pd.read_csv('movies.csv')
links = pd.read_csv('links.csv')
rating_csv = pd.read_csv('ratings.csv')
tags_csv = pd.read_csv('tags.csv')

# UI using streamlit
# streamlit documentation : https://docs.streamlit.io/library/api-reference
st.set_page_config(layout="wide")
hide_streamlit_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            </style>
            """
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.title('Microsoft Engage : Movie recommendation system ')
select_movie = st.selectbox('Movie Name here!', movies['title'].values, key='mix')

recommendation_collab = collaborative_rec(select_movie, movies, rating_csv)
recommendation_content = content_based_rec(select_movie, movies, tags_csv)

if st.button('Recommend'):

    result = intersection(recommendation_collab, recommendation_content)
    for i in range(5 - len(result)):
        result.append(recommendation_content[i])
    tmdb_id = get_tmdb_id(result, movies, links)

    # fetch posters using TMDB_API_KEY from env if present
    recommended_movie_posters = []
    api_key = os.getenv('TMDB_API_KEY')
    for movie_id in tmdb_id:
        poster = fetch_poster(movie_id, api_key=api_key)
        # fallback placeholder text for missing posters
        recommended_movie_posters.append(poster or "")

    # OUTPUT
    st.markdown("<h1 style='text-align: center; color: #a0fbff;'>Our Recommendations</h1>", unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(result[0])
        st.image(recommended_movie_posters[0])
    with col2:
        st.text(result[1])
        st.image(recommended_movie_posters[1])
    with col3:
        st.text(result[2])
        st.image(recommended_movie_posters[2])
    with col4:
        st.text(result[3])
        st.image(recommended_movie_posters[3])
    with col5:
        st.text(result[4])
        st.image(recommended_movie_posters[4])

    col1, col2 = st.columns(2)
    with col1:
        st.write('______________________________________________')
        st.subheader('Movies loved by similar users')
        for i in range(5):
            if i >= len(recommendation_collab):
                st.write('----  lack of user ratings  ----')
                break
            st.write(recommendation_collab[i])
    with col2:
        st.write('______________________________________________')
        st.subheader('Movies with similar content')
        for i in range(5):
            st.write(recommendation_content[i])
