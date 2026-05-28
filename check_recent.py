import pandas as pd

df = pd.read_csv('matches.csv')
df_recent = df[df['season'].isin([2024, 2025])]

active_teams = [
    'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bengaluru', 
    'Kolkata Knight Riders', 'Rajasthan Royals', 'Delhi Capitals', 
    'Punjab Kings', 'Sunrisers Hyderabad', 'Lucknow Super Giants', 'Gujarat Titans'
]

records = []
for t in active_teams:
    played = len(df_recent[(df_recent['team1'] == t) | (df_recent['team2'] == t)])
    wins = len(df_recent[df_recent['winner'] == t])
    win_rate = wins / played if played > 0 else 0
    records.append({
        'Team': t,
        'Played': played,
        'Wins': wins,
        'Win Rate': win_rate
    })

recent_perf = pd.DataFrame(records).sort_values(by='Win Rate', ascending=False)
print("Recent Season (2024-2025) Standings:")
print(recent_perf.to_string(index=False))
