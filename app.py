from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import json
import random
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

# Set random seed for consistency when requested
random.seed(42)

# Load data on startup
df_matches = pd.read_csv('matches.csv')
df_matches['date'] = pd.to_datetime(df_matches['date'])

with open('team_elos.json', 'r') as f:
    team_elos = json.load(f)

with open('team_stats_init.json', 'r') as f:
    team_stats_init = json.load(f)

with open('simulation_results.json', 'r') as f:
    simulation_results = json.load(f)

active_teams = list(team_elos.keys())

HOME_VENUES = {
    'Chennai Super Kings': 'MA Chidambaram Stadium',
    'Mumbai Indians': 'Wankhede Stadium',
    'Royal Challengers Bengaluru': 'M Chinnaswamy Stadium',
    'Kolkata Knight Riders': 'Eden Gardens',
    'Rajasthan Royals': 'Sawai Mansingh Stadium',
    'Delhi Capitals': 'Arun Jaitley Stadium',
    'Punjab Kings': 'Punjab Cricket Association IS Bindra Stadium',
    'Sunrisers Hyderabad': 'Rajiv Gandhi International Stadium',
    'Lucknow Super Giants': 'Ekana Cricket Stadium',
    'Gujarat Titans': 'Narendra Modi Stadium'
}

# Helpers for dynamic prediction
def get_h2h_win_rate(t1, t2):
    h2h = df_matches[
        ((df_matches['team1'] == t1) & (df_matches['team2'] == t2)) |
        ((df_matches['team1'] == t2) & (df_matches['team2'] == t1))
    ]
    if len(h2h) == 0:
        return 0.5
    wins_t1 = len(h2h[h2h['winner'] == t1])
    return wins_t1 / len(h2h)

def get_venue_win_rate(team, venue):
    v_matches = df_matches[
        (df_matches['venue'] == venue) &
        ((df_matches['team1'] == team) | (df_matches['team2'] == team))
    ]
    if len(v_matches) >= 3:
        wins = len(v_matches[v_matches['winner'] == team])
        return wins / len(v_matches)
    else:
        # Fallback to team's recent general win rate (since 2018)
        gen = df_matches[
            (df_matches['season'] >= 2018) &
            ((df_matches['team1'] == team) | (df_matches['team2'] == team))
        ]
        if len(gen) > 0:
            wins = len(gen[gen['winner'] == team])
            return wins / len(gen)
        return 0.5

def get_recent_form(team):
    # Retrieve form rate from pre-calculated stats
    return team_stats_init.get(team, {}).get('recent_form', 0.5)

def predict_match_probability(t1, t2, venue):
    # 1. Elo
    r1 = team_elos.get(t1, 1500)
    r2 = team_elos.get(t2, 1500)
    p_elo = 1.0 / (1.0 + 10 ** ((r2 - r1) / 400.0))
    
    # 2. H2H
    p_h2h = get_h2h_win_rate(t1, t2)
    
    # 3. Form
    f1 = get_recent_form(t1)
    f2 = get_recent_form(t2)
    p_form = f1 / (f1 + f2) if (f1 + f2) > 0 else 0.5
    
    # 4. Venue
    v1 = get_venue_win_rate(t1, venue)
    v2 = get_venue_win_rate(t2, venue)
    p_venue = v1 / (v1 + v2) if (v1 + v2) > 0 else 0.5
    
    # Weights
    w_elo, w_h2h, w_form, w_venue = 0.5, 0.2, 0.2, 0.1
    p1 = w_elo * p_elo + w_h2h * p_h2h + w_form * p_form + w_venue * p_venue
    p2 = 1.0 - p1
    return p1, p2

# ROUTES
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict-winner')
def api_predict_winner():
    return jsonify(simulation_results)

@app.route('/api/team-stats')
def api_team_stats():
    team = request.args.get('team')
    if not team or team not in active_teams:
        return jsonify({'error': 'Invalid team specified'}), 400
        
    # Get Monte Carlo stats for this team
    mc_stats = next((item for item in simulation_results['teams_probabilities'] if item['team'] == team), {})
    
    # Get static init stats (runs, wickets, etc.)
    init_stats = team_stats_init.get(team, {})
    
    # Calculate Head-to-Head stats against other teams
    h2h_list = []
    for other in active_teams:
        if other == team:
            continue
        h2h_matches = df_matches[
            ((df_matches['team1'] == team) & (df_matches['team2'] == other)) |
            ((df_matches['team1'] == other) & (df_matches['team2'] == team))
        ]
        played = len(h2h_matches)
        wins = len(h2h_matches[h2h_matches['winner'] == team])
        h2h_list.append({
            'opponent': other,
            'played': played,
            'wins': wins,
            'losses': played - wins,
            'win_rate': round(wins / played, 3) if played > 0 else 0.5
        })
        
    response_data = {
        'team': team,
        'elo': round(team_elos[team], 1),
        'average_points': mc_stats.get('average_points'),
        'win_probability': mc_stats.get('win_probability'),
        'playoff_probability': mc_stats.get('playoff_probability'),
        'finalist_probability': mc_stats.get('finalist_probability'),
        'most_likely_finish': mc_stats.get('most_likely_finish'),
        'position_distribution': mc_stats.get('position_distribution'),
        'avg_runs': round(init_stats.get('avg_runs', 160), 1),
        'avg_wickets': round(init_stats.get('avg_wickets', 6.5), 1),
        'recent_form': round(init_stats.get('recent_form', 0.5) * 10, 1), # Scaled 1-10
        'overall_win_rate': round(init_stats.get('overall_win_rate', 0.5), 3),
        'h2h': sorted(h2h_list, key=lambda x: x['win_rate'], reverse=True)
    }
    
    return jsonify(response_data)

@app.route('/api/simulate-match')
def api_simulate_match():
    t1 = request.args.get('team1')
    t2 = request.args.get('team2')
    venue = request.args.get('venue')
    
    if not t1 or not t2 or not venue:
        return jsonify({'error': 'Missing parameters'}), 400
        
    if t1 not in active_teams or t2 not in active_teams:
        return jsonify({'error': 'Invalid team'}), 400
        
    p1, p2 = predict_match_probability(t1, t2, venue)
    
    # Generate some realistic simulated runs and wickets
    # based on average runs scored by teams
    r1_avg = team_stats_init.get(t1, {}).get('avg_runs', 165)
    r2_avg = team_stats_init.get(t2, {}).get('avg_runs', 165)
    
    # Add random variance
    runs1 = int(np.random.normal(r1_avg, 25))
    runs2 = int(np.random.normal(r2_avg, 25))
    
    wickets1 = min(10, max(0, int(np.random.normal(6.2, 2.1))))
    wickets2 = min(10, max(0, int(np.random.normal(6.2, 2.1))))
    
    # Ensure runs are positive and not too low
    runs1 = max(80, runs1)
    runs2 = max(80, runs2)
    
    # Determine simulated winner using calculated probabilities
    simulated_winner = t1 if random.random() < p1 else t2
    
    # Adjust runs to ensure winner has higher runs (or adjust runs after chase)
    if simulated_winner == t1:
        if runs1 <= runs2:
            runs1 = runs2 + random.randint(1, 15)
    else:
        if runs2 <= runs1:
            runs2 = runs1 + random.randint(1, 15)
            
    # Key performers (simulated dummy player stats based on historical matches)
    # We will return some mock players based on team
    performers = {
        'Chennai Super Kings': ['Ruturaj Gaikwad', 'Ravindra Jadeja', 'Shivam Dube', 'Matheesha Pathirana'],
        'Mumbai Indians': ['Jasprit Bumrah', 'Suryakumar Yadav', 'Hardik Pandya', 'Rohit Sharma'],
        'Royal Challengers Bengaluru': ['Virat Kohli', 'Rajat Patidar', 'Mohammed Siraj', 'Glenn Maxwell'],
        'Kolkata Knight Riders': ['Sunil Narine', 'Rinku Singh', 'Shreyas Iyer', 'Varun Chakaravarthy'],
        'Rajasthan Royals': ['Yashasvi Jaiswal', 'Sanju Samson', 'Yuzvendra Chahal', 'Riyan Parag'],
        'Delhi Capitals': ['Rishabh Pant', 'Kuldeep Yadav', 'Axar Patel', 'Jake Fraser-McGurk'],
        'Punjab Kings': ['Shashank Singh', 'Arshdeep Singh', 'Sam Curran', 'Harshal Patel'],
        'Sunrisers Hyderabad': ['Travis Head', 'Abhishek Sharma', 'Heinrich Klaasen', 'Pat Cummins'],
        'Lucknow Super Giants': ['KL Rahul', 'Nicholas Pooran', 'Ravi Bishnoi', 'Ayush Badoni'],
        'Gujarat Titans': ['Shubman Gill', 'Sai Sudharsan', 'Rashid Khan', 'Mohit Sharma']
    }
    
    match_hero = random.choice(performers.get(simulated_winner, ['Key Player']))
    
    return jsonify({
        'team1': t1,
        'team2': t2,
        'venue': venue,
        'team1_win_prob': round(p1, 3),
        'team2_win_prob': round(p2, 3),
        'simulated_winner': simulated_winner,
        'simulated_score': {
            t1: f"{runs1}/{wickets1}",
            t2: f"{runs2}/{wickets2}"
        },
        'player_of_match': match_hero
    })

@app.route('/api/simulate-season')
def api_simulate_season():
    # Run a fresh simulation and return all 70 match outcomes, standing changes step-by-step
    group_a = ['Mumbai Indians', 'Kolkata Knight Riders', 'Rajasthan Royals', 'Delhi Capitals', 'Lucknow Super Giants']
    group_b = ['Chennai Super Kings', 'Royal Challengers Bengaluru', 'Sunrisers Hyderabad', 'Punjab Kings', 'Gujarat Titans']
    
    # Re-generate schedule
    schedule = []
    # Within A
    for i, t1 in enumerate(group_a):
        for t2 in group_a[i+1:]:
            home, away = (t1, t2) if random.random() < 0.5 else (t2, t1)
            schedule.append({'home': home, 'away': away, 'venue': HOME_VENUES[home]})
    # Within B
    for i, t1 in enumerate(group_b):
        for t2 in group_b[i+1:]:
            home, away = (t1, t2) if random.random() < 0.5 else (t2, t1)
            schedule.append({'home': home, 'away': away, 'venue': HOME_VENUES[home]})
    # Cross
    for t1 in group_a:
        for t2 in group_b:
            schedule.append({'home': t1, 'away': t2, 'venue': HOME_VENUES[t1]})
            schedule.append({'home': t2, 'away': t1, 'venue': HOME_VENUES[t2]})
            
    random.shuffle(schedule)
    
    points = {team: 0 for team in active_teams}
    wins = {team: 0 for team in active_teams}
    played = {team: 0 for team in active_teams}
    
    match_sequence = []
    
    for idx, match in enumerate(schedule):
        h = match['home']
        a = match['away']
        v = match['venue']
        
        p_h, p_a = predict_match_probability(h, a, v)
        winner = h if random.random() < p_h else a
        loser = a if winner == h else h
        
        points[winner] += 2
        wins[winner] += 1
        played[h] += 1
        played[a] += 1
        
        # Standings at this moment
        curr_standings = sorted(
            active_teams,
            key=lambda t: (points[t], wins[t], team_elos[t]),
            reverse=True
        )
        
        match_sequence.append({
            'match_no': idx + 1,
            'home': h,
            'away': a,
            'venue': v,
            'winner': winner,
            'loser': loser,
            'win_prob': round(p_h if winner == h else p_a, 3),
            'standings': [
                {
                    'team': team,
                    'played': played[team],
                    'points': points[team],
                    'wins': wins[team]
                }
                for team in curr_standings
            ]
        })
        
    # Standings after league stage
    final_league_standings = sorted(
        active_teams,
        key=lambda t: (points[t], wins[t], team_elos[t]),
        reverse=True
    )
    
    t1, t2, t3, t4 = final_league_standings[0], final_league_standings[1], final_league_standings[2], final_league_standings[3]
    
    # Playoff matches
    # Q1
    q1_p1, q1_p2 = predict_match_probability(t1, t2, 'Narendra Modi Stadium')
    q1_winner = t1 if random.random() < q1_p1 else t2
    q1_loser = t2 if q1_winner == t1 else t1
    
    # Elim
    elim_p1, elim_p2 = predict_match_probability(t3, t4, 'Narendra Modi Stadium')
    elim_winner = t3 if random.random() < elim_p1 else t4
    elim_loser = t4 if elim_winner == t3 else t3
    
    # Q2
    q2_p1, q2_p2 = predict_match_probability(q1_loser, elim_winner, 'Narendra Modi Stadium')
    q2_winner = q1_loser if random.random() < q2_p1 else elim_winner
    q2_loser = elim_winner if q2_winner == q1_loser else q1_loser
    
    # Final
    fin_p1, fin_p2 = predict_match_probability(q1_winner, q2_winner, 'Narendra Modi Stadium')
    champion = q1_winner if random.random() < fin_p1 else q2_winner
    runner_up = q2_winner if champion == q1_winner else q1_winner
    
    playoffs = {
        'q1': {'team1': t1, 'team2': t2, 'winner': q1_winner, 'loser': q1_loser},
        'elim': {'team1': t3, 'team2': t4, 'winner': elim_winner, 'loser': elim_loser},
        'q2': {'team1': q1_loser, 'team2': elim_winner, 'winner': q2_winner, 'loser': q2_loser},
        'final': {'team1': q1_winner, 'team2': q2_winner, 'winner': champion, 'runner_up': runner_up}
    }
    
    return jsonify({
        'league_matches': match_sequence,
        'playoffs': playoffs
    })

if __name__ == '__main__':
    # Determine port
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
