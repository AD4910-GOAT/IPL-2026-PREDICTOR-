import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
import joblib

# Load aggregated matches
df = pd.read_csv('matches.csv')

# Ensure date is datetime
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date').reset_index(drop=True)

# List of active 10 teams
active_teams = {
    'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bengaluru', 
    'Kolkata Knight Riders', 'Rajasthan Royals', 'Delhi Capitals', 
    'Punjab Kings', 'Sunrisers Hyderabad', 'Lucknow Super Giants', 'Gujarat Titans'
}

def get_recent_form(team, date, df_hist, n=15):
    # Get matches played by team before date
    team_matches = df_hist[
        ((df_hist['team1'] == team) | (df_hist['team2'] == team)) & 
        (df_hist['date'] < date)
    ]
    if len(team_matches) == 0:
        return 0.5 # Default if no matches
    
    # Get last n matches
    last_n = team_matches.tail(n)
    wins = len(last_n[last_n['winner'] == team])
    return wins / len(last_n)

def get_h2h_win_rate(team1, team2, date, df_hist):
    h2h_matches = df_hist[
        (((df_hist['team1'] == team1) & (df_hist['team2'] == team2)) |
         ((df_hist['team1'] == team2) & (df_hist['team2'] == team1))) &
        (df_hist['date'] < date)
    ]
    if len(h2h_matches) == 0:
        return 0.5
    
    wins = len(h2h_matches[h2h_matches['winner'] == team1])
    return wins / len(h2h_matches)

def get_venue_win_rate(team, venue, date, df_hist, min_matches=3):
    venue_matches = df_hist[
        ((df_hist['team1'] == team) | (df_hist['team2'] == team)) &
        (df_hist['venue'] == venue) &
        (df_hist['date'] < date)
    ]
    if len(venue_matches) < min_matches:
        # Return team's general win rate before this date
        gen_matches = df_hist[
            ((df_hist['team1'] == team) | (df_hist['team2'] == team)) &
            (df_hist['date'] < date)
        ]
        if len(gen_matches) == 0:
            return 0.5
        wins = len(gen_matches[gen_matches['winner'] == team])
        return wins / len(gen_matches)
        
    wins = len(venue_matches[venue_matches['winner'] == team])
    return wins / len(venue_matches)

print("Extracting features for each match...")
features_list = []
labels = []

# We will extract features for matches from 2015 onwards to ensure we have historical context
df_target = df[df['season'] >= 2015].reset_index(drop=True)

for idx, row in df_target.iterrows():
    t1 = row['team1']
    t2 = row['team2']
    winner = row['winner']
    date = row['date']
    venue = row['venue']
    
    # We only train on matches where the winner is known and is one of the active teams (or ignore defunct if we want, but let's keep all for training features, just ensure winner is team1 or team2)
    if pd.isna(winner) or winner not in [t1, t2]:
        continue
        
    # Get features from the perspective of team1
    form_t1 = get_recent_form(t1, date, df)
    form_t2 = get_recent_form(t2, date, df)
    h2h = get_h2h_win_rate(t1, t2, date, df)
    venue_t1 = get_venue_win_rate(t1, venue, date, df)
    venue_t2 = get_venue_win_rate(t2, venue, date, df)
    
    features_list.append([
        form_t1,
        form_t2,
        h2h,
        venue_t1,
        venue_t2,
        form_t1 - form_t2,
        venue_t1 - venue_t2
    ])
    
    # Label is 1 if team1 wins, 0 if team2 wins
    labels.append(1 if winner == t1 else 0)

X = np.array(features_list)
y = np.array(labels)

print(f"Features shape: {X.shape}, Labels shape: {y.shape}")

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
loss = log_loss(y_test, y_pred_proba)

print(f"Model Accuracy: {accuracy:.4f}")
print(f"Model Log Loss: {loss:.4f}")
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# Let's save the model and stats for simulation
# Save model
joblib.dump(model, 'ipl_match_predictor.joblib')

# Save final statistics for each team to initialize the 2026 simulator
final_stats = {}
latest_date = df['date'].max()

for t in active_teams:
    # Get last 15 matches for form
    form = get_recent_form(t, latest_date + pd.Timedelta(days=1), df)
    
    # Get overall win rate
    team_matches = df[((df['team1'] == t) | (df['team2'] == t))]
    wins = len(team_matches[team_matches['winner'] == t])
    overall_win_rate = wins / len(team_matches) if len(team_matches) > 0 else 0.5
    
    # Average runs scored and wickets taken in 2024-2025 for team dashboard stats
    recent_matches = df[df['season'].isin([2024, 2025]) & ((df['team1'] == t) | (df['team2'] == t))]
    avg_runs_scored = 0
    avg_wickets_taken = 0
    match_count = len(recent_matches)
    
    for _, r in recent_matches.iterrows():
        if r['team1'] == t:
            avg_runs_scored += r['runs_team1']
            avg_wickets_taken += r['wickets_team2'] # wickets taken by team1 (bowling to team2)
        else:
            avg_runs_scored += r['runs_team2']
            avg_wickets_taken += r['wickets_team1'] # wickets taken by team2 (bowling to team1)
            
    avg_runs_scored = avg_runs_scored / match_count if match_count > 0 else 160
    avg_wickets_taken = avg_wickets_taken / match_count if match_count > 0 else 6.5
    
    final_stats[t] = {
        'recent_form': form,
        'overall_win_rate': overall_win_rate,
        'avg_runs': avg_runs_scored,
        'avg_wickets': avg_wickets_taken
    }

# Save final stats and head-to-head records
import json
with open('team_stats_init.json', 'w') as f:
    json.dump(final_stats, f, indent=4)

print("Saved model to ipl_match_predictor.joblib and initial team stats to team_stats_init.json!")
