import pandas as pd

df = pd.read_csv('matches.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date').reset_index(drop=True)

team = 'Royal Challengers Bengaluru'
date = pd.to_datetime('2024-03-22')

# Matches played by team before date
team_matches = df[
    ((df['team1'] == team) | (df['team2'] == team)) & 
    (df['date'] < date)
]

print("Total matches before 2024:", len(team_matches))
print("Total wins before 2024:", len(team_matches[team_matches['winner'] == team]))
print("Win rate:", len(team_matches[team_matches['winner'] == team]) / len(team_matches) if len(team_matches) > 0 else 0)

# What about the venue matches?
venue = 'MA Chidambaram Stadium, Chepauk, Chennai'
venue_matches = df[
    ((df['team1'] == team) | (df['team2'] == team)) &
    (df['venue'] == venue) &
    (df['date'] < date)
]
print("Venue matches before 2024:", len(venue_matches))
print("Venue wins before 2024:", len(venue_matches[venue_matches['winner'] == team]))
