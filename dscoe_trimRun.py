import wandb

# Initialize the wandb API
api = wandb.Api()

# Define your run details (find the run_id in the wandb URL)
entity = "rahhuljij-17-san-jose-state-university"      # e.g., your username or team name
project = "coe"    # e.g., "ds-coe-training"
run_id = "9kw7gbxs"  # e.g., "1a2b3c4d"
max_step = 50

# 1. Fetch the original run
print(f"Fetching run: {entity}/{project}/{run_id}")
original_run = api.run(f"{entity}/{project}/{run_id}")

# 2. Extract and filter the history
# Setting pandas=False returns a list of dictionaries
history = original_run.history(pandas=False)
filtered_history = [row for row in history if row.get("_step", 0) <= max_step]

print(f"Found {len(history)} total steps. Truncating to {len(filtered_history)} steps.")

# 3. Initialize a new run to replace the old one
new_run = wandb.init(
    entity=entity,
    project=project,
    config=original_run.config,
    name=f"{original_run.name}-truncated",
    tags=original_run.tags + ["truncated", "merged-ready"]
)

# 4. Log the filtered data to the new run
for row in filtered_history:
    # Remove wandb internal keys (like _step, _runtime, _timestamp) to avoid conflicts
    clean_row = {k: v for k, v in row.items() if not k.startswith('_')}
    
    # Explicitly pass the step to maintain exact alignment
    new_run.log(clean_row, step=row.get("_step"))

new_run.finish()

print(f"Success! New run '{new_run.name}' created.")
print("You can now group this run with your resumed run (step 50-500) in the wandb UI and delete the original.")