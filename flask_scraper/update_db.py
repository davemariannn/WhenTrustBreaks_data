import requests
from bs4 import BeautifulSoup
import sqlite3
import time
import re

def get_game_details(game_id):
    url = f"https://store.steampowered.com/app/{game_id}/"
    print(f"Fetching details for game ID: {game_id}")
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')

    if not soup.find('div', class_='date'):
        print(f"Game ID {game_id} does not have a release date, skipping.")
        return None

    try:
        date_text = soup.find('div', class_='date').text.strip()
        release_year = int(date_text.split()[-1])
        if release_year < 2017:
            print(f"Game ID {game_id} released before 2017, skipping.")
            return None
    except:
        print(f"Could not parse release date for game ID {game_id}, skipping.")
        return None

    title = soup.find('div', class_='apphub_AppName').text.strip()

    try:
        price = soup.find('div', class_='game_purchase_price').text.strip()
    except AttributeError:
        price = None

    try:
        rating = soup.find('span', class_='game_review_summary').text.strip()
    except AttributeError:
        rating = None

    try:
        developer = soup.find('div', class_='dev_row').find('div', class_='summary column').find('a').text.strip()
    except AttributeError:
        developer = None

    try:
        publisher = soup.find_all('div', class_='dev_row')[1].find('div', class_='summary column').find('a').text.strip()
    except (AttributeError, IndexError):
        publisher = None

    try:
        reviews = soup.find_all('div', class_='summary_section')[0].find_all('span')[1].text.strip()
        reviews = re.sub(r'\D', '', reviews)
    except (AttributeError, IndexError):
        reviews = None

    tags = [tag.text.strip() for tag in soup.find_all('a', class_='app_tag')]

    print(f"Successfully fetched game: {title} (ID: {game_id})")
    return game_id, title, price, developer, publisher, rating, reviews, tags

def scrape_steam(start_id=1, end_id=100):
    print(f"Starting to scrape Steam games from ID {start_id} to {end_id}")
    games = []
    tags = []

    for game_id in range(start_id, end_id):
        game_details = get_game_details(game_id)
        if game_details:
            game_id, title, price, developer, publisher, rating, reviews, game_tags = game_details
            games.append((game_id, title, price, developer, publisher, rating, reviews))

            for tag in game_tags:
                tags.append((game_id, tag))
        time.sleep(1)

    print(f"Finished scraping games. Total games fetched: {len(games)}")
    return games, tags

def create_database(games, tags):
    print("Starting database creation...")
    conn = sqlite3.connect('steam_games.db')
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY,
            title TEXT,
            price TEXT,
            developer TEXT,
            publisher TEXT,
            rating TEXT,
            reviews TEXT
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS tags (
            game_id INTEGER,
            tag TEXT,
            FOREIGN KEY(game_id) REFERENCES games(id)
        )
    ''')

    c.executemany('INSERT OR REPLACE INTO games (id, title, price, developer, publisher, rating, reviews) VALUES (?, ?, ?, ?, ?, ?, ?)', games)
    c.executemany('INSERT INTO tags (game_id, tag) VALUES (?, ?)', tags)
    conn.commit()
    conn.close()
    print("Database created and populated successfully.")

if __name__ == '__main__':
    start_id = 300000
    end_id = 400000
    games, tags = scrape_steam(start_id, end_id)
    create_database(games, tags)
