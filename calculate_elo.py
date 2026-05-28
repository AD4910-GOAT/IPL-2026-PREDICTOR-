import pandas as pd
import numpy as np

# Load matches
df = pd.read_csv('matches.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date').reset_index(drop=True)

# List of all teams in the history
all_teams = pd.concat([df['team1'], df['team2']]).unique()
print(f"Total unique teams in history: {len(all_teams)}")

# Initialize Elo ratings
elo_ratings = {team: 1500.0 for team in all_teams}

# We can adjust K-factor. Let's use K=32.
K = 32

# Track Elo history for analysis
elo_history = []
correct_predictions = 0
total_valid_matches = 0

for idx, row in df.iterrows():
    t1 = row['team1']
    t2 = row['team2']
    winner = row['winner']
    
    if pd.isna(winner) or winner not in [t1, t2]:
        continue
        
    r1 = elo_ratings[t1]
    r2 = elo_ratings[t2]
    
    # Expected scores (probabilities)
    exp1 = 1.0 / (1.0 + 10 ** ((r2 - r1) / 400.0))
    exp2 = 1.0 - exp1
    
    # Actual outcome
    out1 = 1.0 if winner == t1 else 0.0
    out2 = 1.0 - out1
    
    # Predict winner based on higher Elo
    predicted_winner = t1 if r1 > r2 else t2
    if predicted_winner == winner:
        correct_predictions += 1
    total_valid_matches += 1
    
    # Update Elo ratings
    elo_ratings[t1] = r1 + K * (out1 - exp1)
    elo_ratings[t2] = r2 + K * (out2 - exp2)
    
    elo_history.append({
        'match_id': row['match_id'],
        'date': row['date'],
        'team1': t1,
        'team2': t2,
        'elo_t1_before': r1,
        'elo_t2_before': r2,
        'winner': winner,
        'elo_t1_after': elo_ratings[t1],
        'elo_t2_after': elo_ratings[t2]
    })

print(f"Elo Prediction Accuracy: {correct_predictions / total_valid_matches:.4f} (on {total_valid_matches} matches)")

# Display current Elo ratings of active teams
active_teams = [
    'Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bengaluru', 
    'Kolkata Knight Riders', 'Rajasthan Royals', 'Delhi Capitals', 
    'Punjab Kings', 'Sunrisers Hyderabad', 'Lucknow Super Giants', 'Gujarat Titans'
]

print("\nFinal Elo Ratings after 2025 season:")
active_elos = {team: elo_ratings[team] for team in active_teams}
sorted_elos = sorted(active_elos.items(), key=lambda x: x[1], reverse=True)
for team, elo in sorted_elos:
    print(f"{team}: {elo:.2f}")

# Save final Elo ratings to JSON
import json
with open('team_elos.json', 'w') as f:
    json.dump(active_elos, f, indent=4)
