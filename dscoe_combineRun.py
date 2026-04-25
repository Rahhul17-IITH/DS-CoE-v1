import wandb
import pandas as pd
import numpy as np

api = wandb.Api()

# --- Configuration ---
entity = "rahhuljij-17-san-jose-state-university"      # e.g., your username or team name
project = "coe"    # e.g., "ds-coe-training"

# Insert your 10 run IDs in chronological order. 
# The first one should be your newly created truncated run.
run_ids = [
    "j189g3os", 
    "fjhdc1ns", 
    "ofebshnv", 
    "5zjmxgb6",
    "nd26eqhz",
    "6c301t4w"
]

print("Fetching and combining histories...")
all_history_dfs = []
master_config = None
master_tags = ["master-merged", "ds-coe"]

for i, run_id in enumerate(run_ids):
    run = api.run(f"{entity}/{project}/{run_id}")
    
    # Grab the config from the very first run to use for the master run
    if i == 0:
        master_config = run.config
        
    # Fetch history (samples=10000 ensures we get all points, not just a sample)
    df = run.history(samples=10000)
    all_history_dfs.append(df)
    print(f"Fetched {len(df)} steps from run {i+1}/10")

# --- Process and Clean Data ---
# Combine all dataframes
merged_df = pd.concat(all_history_dfs, ignore_index=True)

# Sort strictly by the step counter
if '_step' in merged_df.columns:
    merged_df = merged_df.sort_values(by='_step')
    # If there are overlapping steps from resumes, keep the last logged version
    merged_df = merged_df.drop_duplicates(subset=['_step'], keep='last')

print(f"Total unique steps after merging: {len(merged_df)}")

# --- Create and Populate the Master Run ---
print("Initializing Master Run...")
new_run = wandb.init(
    entity=entity,
    project=project,
    config=master_config,
    name="ds-coe-500-steps-master",
    tags=master_tags
)

print("Uploading stitched data...")
for index, row in merged_df.iterrows():
    step = int(row['_step'])
    
    # Convert row to dict and remove NaNs (important for sparse metrics like eval loss)
    data = row.to_dict()
    clean_data = {
        k: v for k, v in data.items() 
        if not k.startswith('_') and pd.notna(v)
    }
    
    # Log to the new run
    new_run.log(clean_data, step=step)

new_run.finish()
print(f"Success! Master run '{new_run.name}' created.")