from flask import Flask, render_template, request
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

def get_db_connection():
    conn = sqlite3.connect('steam_games.db')
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def index():
    conn = get_db_connection()
    games = conn.execute('SELECT * FROM games').fetchall()
    conn.close()
    return render_template('index.html', games=games)

@app.route('/compare', methods=['GET', 'POST'])
def compare():
    if request.method == 'POST':
        games_to_compare = request.form.getlist('games')
        if games_to_compare:
            conn = get_db_connection()
            query = 'SELECT * FROM games WHERE id IN ({})'.format(','.join('?' for _ in games_to_compare))
            selected_games = conn.execute(query, games_to_compare).fetchall()
            conn.close()

            df = pd.DataFrame(selected_games)
            df['price'] = df['price'].str.replace('$', '').astype(float)
            img = io.BytesIO()

            df.plot(kind='bar', x='title', y='price')
            plt.savefig(img, format='png')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()

            return render_template('compare.html', plot_url=plot_url)

    conn = get_db_connection()
    games = conn.execute('SELECT * FROM games').fetchall()
    conn.close()
    return render_template('compare.html', games=games)

if __name__ == '__main__':
    app.run(debug=True)
