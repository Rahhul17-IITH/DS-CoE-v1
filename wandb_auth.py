import os
import wandb

# 1. Retrieve the key from Colab Secrets
wandb_key = os.getenv('WANDB_API_KEY')


# 2. Log in directly using the key
wandb.login(key=wandb_key)