from flax import nnx
import jax
import jax.numpy as jnp
import optax
from orbax import checkpoint as ocp
import qwix


BATCH_SIZE = 16  # Adjust based on your TPU memory and model size.
MAX_TARGET_LENGTH = 256

# Model
# MESH = [
#     (1, 8),
#     ("fsdp", "tp"),
# ]  # Adjust based on your TPU memory and model size.
# LoRA
RANK = 16
ALPHA = 2.0

# Train
MAX_STEPS = 100
EVAL_EVERY_N_STEPS = 20
NUM_EPOCHS = 3


# Checkpoint saving
INTERMEDIATE_CKPT_DIR = "/Users/apurva/projects/viral/engage/intermediate_ckpt/"
CKPT_DIR = "/Users/apurva/projects/viral/engage/ckpts/"
PROFILING_DIR = "/Users/apurva/projects/viral/engage/profiling/"

def create_dir(path):
  try:
    os.makedirs(path, exist_ok=True)
    logging.info(f"Created dir: {path}")
  except OSError as e:
    logging.error(f"Error creating directory '{path}': {e}")


create_dir(INTERMEDIATE_CKPT_DIR)
create_dir(CKPT_DIR)
create_dir(PROFILING_DIR)

from transformers import AutoTokenizer, AutoModelForMaskedLM
from huggingface_hub import snapshot_download

model_id = "answerdotai/ModernBERT-base"

tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
model = AutoModelForMaskedLM.from_pretrained("answerdotai/ModernBERT-base")

local_model_path = snapshot_download(
    repo_id=model_id, ignore_patterns=ignore_patterns
)
MODEL_CP_PATH = local_model_path
