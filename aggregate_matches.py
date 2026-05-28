import pandas as pd
import numpy as np

csv_path = r"C:\Users\lenovo\.cache\kagglehub\datasets\chaitu20\ipl-dataset2008-2025\versions\2\IPL.csv"

columns_to_load = [
    'match_id', 'date', 'season', 'venue', 'city', 'innings', 
    'batting_team', 'bowling_team', 'runs_total', 'wicket_kind', 
    'match_won_by', 'toss_winner', 'toss_decision', 'result_type'
]

print("Loading dataset...")
df = pd.read_csv(csv_path, usecols=columns_to_load, low_memory=False)
print("Data loaded. Raw shape:", df.shape)

# Normalize team names
team_mapping = {
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Delhi Daredevils': 'Delhi Capitals',
    'Kings XI Punjab': 'Punjab Kings',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Rising Pune Supergiant': 'Rising Pune Supergiants'
}

def clean_team_name(team):
    if not isinstance(team, str):
        return team
    return team_mapping.get(team, team)

df['batting_team'] = df['batting_team'].apply(clean_team_name)
df['bowling_team'] = df['bowling_team'].apply(clean_team_name)
df['toss_winner'] = df['toss_winner'].apply(clean_team_name)
df['match_won_by'] = df['match_won_by'].apply(clean_team_name)

# Normalize venue names
venue_mapping = {
    'Arun Jaitley Stadium, Delhi': 'Arun Jaitley Stadium',
    'Feroz Shah Kotla': 'Arun Jaitley Stadium',
    'Feroz Shah Kotla Ground': 'Arun Jaitley Stadium',
    'Brabourne Stadium, Mumbai': 'Brabourne Stadium',
    'Dr DY Patil Sports Academy, Mumbai': 'Dr DY Patil Sports Academy',
    'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam': 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium',
    'Eden Gardens, Kolkata': 'Eden Gardens',
    'Himachal Pradesh Cricket Association Stadium, Dharamsala': 'Himachal Pradesh Cricket Association Stadium',
    'M Chinnaswamy Stadium, Bengaluru': 'M Chinnaswamy Stadium',
    'M.Chinnaswamy Stadium': 'M Chinnaswamy Stadium',
    'MA Chidambaram Stadium, Chepauk': 'MA Chidambaram Stadium',
    'MA Chidambaram Stadium, Chepauk, Chennai': 'MA Chidambaram Stadium',
    'MA Chidambaram Stadium': 'MA Chidambaram Stadium',
    'Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur': 'Maharaja Yadavindra Singh International Cricket Stadium',
    'Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh': 'Maharaja Yadavindra Singh International Cricket Stadium',
    'Maharashtra Cricket Association Stadium, Pune': 'Maharashtra Cricket Association Stadium',
    'Narendra Modi Stadium, Ahmedabad': 'Narendra Modi Stadium',
    'Sardar Patel Stadium, Motera': 'Narendra Modi Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali': 'Punjab Cricket Association IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh': 'Punjab Cricket Association IS Bindra Stadium',
    'Punjab Cricket Association Stadium, Mohali': 'Punjab Cricket Association IS Bindra Stadium',
    'Rajiv Gandhi International Stadium, Uppal': 'Rajiv Gandhi International Stadium',
    'Rajiv Gandhi International Stadium, Uppal, Hyderabad': 'Rajiv Gandhi International Stadium',
    'Rajiv Gandhi International Cricket Stadium, Uppal': 'Rajiv Gandhi International Stadium',
    'Sawai Mansingh Stadium, Jaipur': 'Sawai Mansingh Stadium',
    'Wankhede Stadium, Mumbai': 'Wankhede Stadium',
    'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow': 'Ekana Cricket Stadium',
    'Zayed Cricket Stadium, Abu Dhabi': 'Zayed Cricket Stadium',
    'Sheikh Zayed Stadium': 'Zayed Cricket Stadium'
}

def clean_venue_name(venue):
    if not isinstance(venue, str):
        return venue
    venue_trimmed = venue.strip()
    return venue_mapping.get(venue_trimmed, venue_trimmed)

df['venue'] = df['venue'].apply(clean_venue_name)

# Normalize seasons
def clean_season(season):
    if pd.isna(season):
        return np.nan
    season_str = str(season).strip()
    if '/' in season_str:
        return int(season_str.split('/')[0])
    try:
        return int(float(season_str))
    except:
        return np.nan

df['season'] = df['season'].apply(clean_season)

print("Aggregating match-level data...")

# Group by match_id to extract match-level statistics
matches_list = []
grouped = df.groupby('match_id')

for match_id, group in grouped:
    season = group['season'].iloc[0]
    date = group['date'].iloc[0]
    venue = group['venue'].iloc[0]
    city = group['city'].iloc[0]
    toss_winner = group['toss_winner'].iloc[0]
    toss_decision = group['toss_decision'].iloc[0]
    winner = group['match_won_by'].iloc[0]
    result_type = group['result_type'].iloc[0]
    
    inn1_df = group[group['innings'] == 1]
    inn2_df = group[group['innings'] == 2]
    
    if len(inn1_df) == 0:
        continue
        
    team1 = inn1_df['batting_team'].iloc[0]
    team2 = inn1_df['bowling_team'].iloc[0]
    
    runs1 = inn1_df['runs_total'].sum()
    wickets1 = inn1_df['wicket_kind'].notna().sum()
    
    runs2 = inn2_df['runs_total'].sum() if len(inn2_df) > 0 else 0
    wickets2 = inn2_df['wicket_kind'].notna().sum() if len(inn2_df) > 0 else 0
    
    matches_list.append({
        'match_id': match_id,
        'season': season,
        'date': date,
        'venue': venue,
        'city': city,
        'team1': team1,
        'team2': team2,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'runs_team1': runs1,
        'wickets_team1': wickets1,
        'runs_team2': runs2,
        'wickets_team2': wickets2,
        'winner': winner,
        'result_type': result_type
    })

matches_df = pd.DataFrame(matches_list)
print("Aggregated matches shape:", matches_df.shape)

# Save to CSV
matches_df.to_csv("matches.csv", index=False)
print("Saved to matches.csv successfully!")
