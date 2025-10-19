# Finding-Movies
Microsoft engage : movie recommendation system (ML project) <br/>
Deployed site link :- [Finding_Movies](https://finding-movies-vtfg.onrender.com/) <br/>
Loading the site for the first time may take some time.<br/>

<h2> Installing dependencies </h2>
pip install pandas<br/>
pip install streamlit<br/>
pip install nltk<br/>
pip install scikit-learn
<h2>Running the web application on local environment</h2>
1) Download the project on you device<br/>
2) Open it on any ide (mine : Pycharm)<br/>
3) Download all the above mentioned dependencies<br/>
4) Run "streamlit run main.py" on the terminal and you are good to go!<br/><br/>

Environment variables
---------------------
This project uses The Movie Database (TMDB) to fetch posters. Create a file named `.env` in the project root or set the environment variable `TMDB_API_KEY` with your API key.

There is a sample file `.env.example` included. Do not commit your real API key to Git.


Choose any movie and hit that recommend button and your page would look like this! 

![1](https://user-images.githubusercontent.com/77923967/170862535-c851878a-1139-4b5f-a411-492e178a99b0.jpg)
![2](https://user-images.githubusercontent.com/77923967/170862537-7a476472-ec64-49b3-a211-0009cd57b767.jpg)
