import pandas as pd
import re

df = pd.read_csv('working_papers/qualcoder_all_english.csv')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = text.replace('"', "'")
    text = text.replace('|', '!')
    return text

df['Review_Text'] = df['Review_Text'].apply(clean_text)

cols = [c for c in df.columns if c != 'Review_Text'] + ['Review_Text']
df = df[cols]

df.to_csv('working_papers/qualcoder_pipe.csv',
          sep='|',
          index=False,
          quoting=3)

with open('working_papers/qualcoder_pipe.csv', 'r') as f:
    header = f.readline().strip()
    first_row = f.readline().strip()

print("Header:", header[:100])
print("First row pipes:", header.count('|'))
print("First data row pipes:", first_row.count('|'))
print("Expected pipes:", len(df.columns) - 1)
