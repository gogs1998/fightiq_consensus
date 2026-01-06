# Data Directory

Place your UFC fight data CSV file here.

## Required Format

Your CSV must have at minimum:
- `event_date` - Date of the fight
- `f_1_name` - Fighter 1 name  
- `f_2_name` - Fighter 2 name
- `winner` - Name of the winner

## Optional Columns

For better predictions, include:
- `f_1_odds`, `f_2_odds` - Betting odds
- `f_1_SLpM`, `f_2_SLpM` - Strikes landed per minute
- `f_1_SApM`, `f_2_SApM` - Strikes absorbed per minute
- `f_1_Str_Acc`, `f_2_Str_Acc` - Striking accuracy
- `f_1_Str_Def`, `f_2_Str_Def` - Striking defense
- `f_1_TD_Avg`, `f_2_TD_Avg` - Takedown average
- `f_1_TD_Acc`, `f_2_TD_Acc` - Takedown accuracy
- `f_1_Sub_Avg`, `f_2_Sub_Avg` - Submission average
- `reach_diff`, `height_diff` - Physical differences
- `title_fight` - Is title fight (0/1)
- `f_1_Stance`, `f_2_Stance` - Fighter stances
