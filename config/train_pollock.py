# 150M pretraining baseline with the fresh Gollem-v5 49,152-token BPE.

out_dir = 'out-training'
eval_interval = 250
eval_iters = 200
eval_full_val = True
eval_train_shuffle = True
eval_shuffle_seed = 4242
log_interval = 10
always_save_checkpoint = True
checkpoint_keep = 3
init_from = 'scratch'

tracking_project = 'pollock'
tracking_run_name = '500m-screen'
tracking_experiment = '150m-screening'
tracking_backend = 'none'  # opt in with config/tracking_fabryka.py

dataset = 'screening_500m_gollem_v5'
data_dir = 'data/screening_500m_gollem_v5'
tokenizer_file = 'tokenizer/tokenizer.json'  # relative to data_dir
corpus_plan = 'screening_corpus_plan.json'
corpus_manifest = 'manifest.json'  # relative to data_dir
dataset_revision = '49916cc28d24a2fcb3f48c28bd422b74c83b2390'
expected_train_tokens = 499_875_841
expected_val_tokens = 4_375_762
expected_train_sha256 = '80fafac4ff60a2e2ae6fd8ec34ea484f2189b7a0b32a2e0163b56c665af0e666'
expected_val_sha256 = 'f7d482b4ca25c2d7431c81303a2a803c39acaceaa5ae8171803a77db92e839f9'
expected_tokenizer_sha256 = 'bb96bcd6f0113dada708888d7c74f3327f6e7057268447993287bced04880984'
data_sampling = 'sequential'
train_passes = 1
data_shuffle = True
data_shuffle_seed = 1337

# Architecture (shape, vocabulary, context) lives in a versioned model spec.
model_spec = 'models/pollock-150m.json'

# 6 * 2048 * 40 = 491,520 target tokens per full optimizer step.
batch_size = 6
gradient_accumulation_steps = 5 * 8

muon_learning_rate = 1e-2
muon_min_lr = 1e-3
muon_weight_decay = 1e-2
muon_momentum = 0.95
muon_momentum_start = 0.95
muon_momentum_warmup_iters = 0
muon_momentum_warmup_targets = 0
muon_adjust_lr_fn = 'original'
learning_rate = 3e-4
min_lr = 3e-5
adamw_weight_decay = 1e-2
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# Derived from the loader at runtime so batch/DDP overrides remain valid.
max_iters = -1
lr_decay_iters = -1
lr_decay_fraction = 0.0
lr_schedule = 'cosine'
warmup_iters = 200

init_zero_attention_output = False
init_zero_mlp_output = False
