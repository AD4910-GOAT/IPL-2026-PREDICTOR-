import pandas as pd
import numpy as np

df = pd.read_csv('matches.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date').reset_index(drop=True)

from train_model import get_recent_form, get_h2h_win_rate, get_venue_win_rate

df_target = df[df['season'] >= 2024].reset_index(drop=True)
print("Inspecting 5 matches from 2024:")
for i in range(5):
    row = df_target.iloc[i]
    t1 = row['team1']
    t2 = row['team2']
    winner = row['winner']
    date = row['date']
    venue = row['venue']
    
    form_t1 = get_recent_form(t1, date, df)
    form_t2 = get_recent_form(t2, date, df)
    h2h = get_h2h_win_rate(t1, t2, date, df)
    venue_t1 = get_venue_win_rate(t1, venue, date, df)
    venue_t2 = get_venue_win_rate(t2, venue, date, df)
    
    print(f"\nMatch: {t1} vs {t2} (Winner: {winner})")
    print(f"Date: {date.strftime('%Y-%m-%d')}, Venue: {venue}")
    print(f"  Team 1 Form: {form_t1:.2f}, Team 2 Form: {form_t2:.2f}")
    print(f"  Head-to-head: {h2h:.2f}")
    print(f"  Venue Team 1: {venue_t1:.2f}, Venue Team 2: {venue_t2:.2f}")
