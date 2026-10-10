"""
Train Pollock on one GPU or with distributed data parallel (DDP). A training
recipe is composed from a Python baseline, a model spec, and an experiment JSON:

$ python train.py config/train_pollock.py --experiment=experiments/pretrain-500m-screen.json

Under DDP, launch the same command with torchrun:

$ torchrun --standalone --nproc_per_node=1 train.py config/train_pollock.py \
    --experiment=experiments/pretrain-500m-screen.json

tools/launch_training.sh wraps this with the pre-launch checks used for the
frozen screening run.
"""

import os
import shutil
import time
import math
import pickle
import json
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT
from token_loader import SequentialTokenLoader
from tracking import create_tracker
from experiment_config import learning_rate_at_step, momentum_at_step, resolved_experiment
import corpus_check
import bits_per_byte

# -----------------------------------------------------------------------------
# default values; recipes override them through config files and experiment JSON
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200 # train-eval batches and the validation cap unless eval_full_val
eval_full_val = False # sequential validation consumes the complete split
eval_train_shuffle = False # fixed corpus-wide train-eval sample
eval_shuffle_seed = 1337
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
checkpoint_keep = 0 # number of rotating ckpt-step-XXXXXXXX.pt snapshots
checkpoint_interval = 0 # updates between checkpoints; 0 saves with each evaluation
checkpoint_best = True # with an interval, also save ckpt-best.pt on validation improvement
resume_from = '' # checkpoint file used when init_from='resume' (default: out_dir/ckpt-latest.pt)
init_from = 'scratch' # 'scratch' or 'resume'
experiment = '' # versioned experiment JSON applied after the Python baseline
experiment_name = ''
experiment_sha256 = ''
experiment_canonical_json = ''
# optional experiment tracking; adapters are selected by separate config files
tracking_backend = 'none'
tracking_project = 'pollock'
tracking_run_name = 'training-run'
tracking_experiment = ''
tracking_resume = True # False forks a resumed checkpoint into a new tracked run
# data
dataset = 'openwebtext'
data_dir = '' # defaults to data/<dataset>
tokenizer_file = '' # persisted for sampling from custom-tokenizer checkpoints
dataset_revision = '' # immutable dataset revision for run provenance
expected_train_tokens = 0 # 0 disables packaged-corpus size validation
expected_val_tokens = 0
corpus_plan = ''
corpus_manifest = ''
expected_train_sha256 = ''
expected_val_sha256 = ''
expected_tokenizer_sha256 = ''
verify_token_ids = True # fail when stored token IDs exceed the model vocabulary
data_sampling = 'random' # 'random' or 'sequential'
train_passes = 1 # used by the deterministic sequential loader
data_shuffle = False # deterministically permute fixed windows in each sequential pass
data_shuffle_seed = 1337
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
expected_world_size = 0 # 0 disables an exact DDP world-size requirement
global_targets_per_update = 0 # 0 disables the resolved global-batch guard
target_tokens = 0 # exact experiment exposure; 0 disables the guard
# model
model_spec = '' # versioned model-architecture JSON applied after the Python baseline
model_spec_name = ''
model_spec_sha256 = ''
n_layer = 12
n_head = 12
n_kv_head = 0 # 0 means ordinary MHA with one KV head per query head
n_embd = 768
n_inner = 0 # 0 means the GPT-2 default of 4 * n_embd
mlp_variant = 'gelu' # 'gelu' or gated 'swiglu'
rope_theta = 10000.0
init_distribution = 'normal'
init_std = 0.02
init_residual_scale = 'gpt2'
init_zero_attention_output = False
init_zero_mlp_output = False
model_init_source = 'scratch' # scratch or weights-only initialization from checkpoint
model_init_checkpoint = ''
seed = 1337
vocab_size = 0 # 0 means infer from data/<dataset>/meta.pkl
max_model_params = 0 # 0 disables the total trainable-parameter ceiling
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside Linear layers? (normalization layers have none)
# Muon plus auxiliary AdamW optimizer
muon_learning_rate = 2e-2
muon_min_lr = 2e-3
muon_weight_decay = 1e-2
muon_momentum = 0.95
muon_momentum_start = 0.95
muon_momentum_warmup_iters = 0
muon_momentum_warmup_targets = 0
muon_adjust_lr_fn = 'original'
learning_rate = 3e-4 # auxiliary AdamW max learning rate
max_iters = 600000 # total number of training iterations
adamw_weight_decay = 1e-2
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
lr_schedule = 'cosine' # constant, cosine, or linear after warmup
warmup_iters = 2000 # how many steps to warm up for
warmup_targets = 0 # experiment provenance; derived JSON uses token units
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
lr_decay_targets = 0 # experiment provenance; derived JSON uses token units
lr_decay_fraction = 0.0 # WSD fraction of the horizon reserved for final decay
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# system
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")
if expected_world_size and ddp_world_size != expected_world_size:
    raise ValueError(
        f"experiment requires world size {expected_world_size}, got {ddp_world_size}"
    )
if global_targets_per_update and tokens_per_iter != global_targets_per_update:
    raise ValueError(
        f"resolved batch requires {global_targets_per_update:,} targets/update, "
        f"runtime produces {tokens_per_iter:,}"
    )
if target_tokens and max_iters > 0 and max_iters * tokens_per_iter != target_tokens:
    raise ValueError(
        f"resolved horizon requires {target_tokens:,} targets, but "
        f"max_iters * targets/update is {max_iters * tokens_per_iter:,}"
    )

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = data_dir or os.path.join('data', dataset)
config['data_dir'] = data_dir
# Bundle files resolve against data_dir, so one --data_dir relocates the corpus.
if tokenizer_file:
    tokenizer_file = corpus_check.bundle_path(data_dir, tokenizer_file)
    config['tokenizer_file'] = tokenizer_file
if corpus_manifest:
    corpus_manifest = corpus_check.bundle_path(data_dir, corpus_manifest)
    config['corpus_manifest'] = corpus_manifest
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype='<u2', mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype='<u2', mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

if data_sampling not in {'random', 'sequential'}:
    raise ValueError("data_sampling must be 'random' or 'sequential'")
if data_sampling != 'sequential' and (eval_full_val or eval_train_shuffle):
    raise ValueError(
        "eval_full_val and eval_train_shuffle require sequential data sampling"
    )
if checkpoint_keep < 0:
    raise ValueError("checkpoint_keep must be non-negative")
if checkpoint_interval < 0:
    raise ValueError("checkpoint_interval must be non-negative")
if resume_from and init_from != 'resume':
    raise ValueError("resume_from requires init_from='resume'")
if init_from not in {'scratch', 'resume'}:
    raise ValueError("init_from must be scratch or resume")
if tracking_backend == 'fabryka' and not os.environ.get('FABRYKA_API_KEY'):
    raise ValueError(
        "FABRYKA_API_KEY must be set before starting Fabryka-tracked training"
    )
if master_process:
    corpus_check.verify_corpus(
        train_path=os.path.join(data_dir, 'train.bin'),
        val_path=os.path.join(data_dir, 'val.bin'),
        tokenizer_path=tokenizer_file,
        manifest_path=corpus_manifest,
        expected_train_sha256=expected_train_sha256,
        expected_val_sha256=expected_val_sha256,
        expected_tokenizer_sha256=expected_tokenizer_sha256,
        dataset_revision=dataset_revision,
    )

train_loader = None
if data_sampling == 'sequential':
    train_loader = SequentialTokenLoader(
        os.path.join(data_dir, 'train.bin'),
        batch_size=batch_size,
        block_size=block_size,
        passes=train_passes,
        rank=ddp_rank if ddp else 0,
        world_size=ddp_world_size,
        device=device,
        shuffle=data_shuffle,
        shuffle_seed=data_shuffle_seed,
    )
    if expected_train_tokens and len(train_loader.data) != expected_train_tokens:
        raise ValueError(
            f"training corpus has {len(train_loader.data):,} tokens; "
            f"expected {expected_train_tokens:,}"
        )
    if expected_val_tokens:
        val_bytes = os.path.getsize(os.path.join(data_dir, 'val.bin'))
        if val_bytes != expected_val_tokens * np.dtype('<u2').itemsize:
            raise ValueError(
                f"validation corpus has {val_bytes // 2:,} tokens; "
                f"expected {expected_val_tokens:,}"
            )
    required_iters = math.ceil(
        train_loader.total_samples
        / (batch_size * ddp_world_size * gradient_accumulation_steps)
    )
    if max_iters < 0:
        max_iters = required_iters
    elif max_iters == 0:
        raise ValueError("max_iters must be positive or -1 for the complete loader")
    if lr_decay_iters < 0:
        lr_decay_iters = required_iters
    config['max_iters'] = max_iters
    config['lr_decay_iters'] = lr_decay_iters
    print(
        f"sequential training will consume {train_loader.transitions_per_pass:,} "
        f"targets per pass for {train_passes} passes in {required_iters:,} iterations; "
        f"configured stop is {max_iters:,} iterations"
    )
elif max_iters < 0 or lr_decay_iters < 0:
    raise ValueError("random sampling requires non-negative max_iters and lr_decay_iters")

experiment_record = None
if experiment:
    experiment_record = {
        'schema_version': 1,
        'name': experiment_name,
        'path': experiment,
        'sha256': experiment_sha256,
        'definition': json.loads(experiment_canonical_json),
        'resolved': resolved_experiment(config),
    }
    config['experiment'] = experiment_record
    if master_process:
        resolved_path = os.path.join(out_dir, 'experiment-resolved.json')
        temporary_path = resolved_path + '.tmp'
        with open(temporary_path, 'w') as handle:
            json.dump(experiment_record, handle, indent=2, sort_keys=True)
            handle.write('\n')
        os.replace(temporary_path, resolved_path)

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9
tracking_state = None

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
model_args = dict(n_layer=n_layer, n_head=n_head,
                  n_kv_head=n_kv_head or n_head, n_embd=n_embd,
                  n_inner=n_inner or None, mlp_variant=mlp_variant,
                  rope_theta=rope_theta,
                  init_distribution=init_distribution,
                  init_std=init_std,
                  init_residual_scale=init_residual_scale,
                  init_zero_attention_output=init_zero_attention_output,
                  init_zero_mlp_output=init_zero_mlp_output,
                  block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) # start with model_args from command line
if init_from == 'scratch':
    # init a new model from scratch
    print("Initializing a new model from scratch")
    # determine the vocab size we'll use for from-scratch training
    if not vocab_size and meta_vocab_size is None:
        raise ValueError(
            "vocab_size is unset: define it in a model spec or provide meta.pkl in data_dir"
        )
    model_args['vocab_size'] = vocab_size or meta_vocab_size
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    if model_init_source == 'checkpoint':
        source_checkpoint = torch.load(
            model_init_checkpoint,
            map_location=device,
            weights_only=False,
        )
        source_model_args = source_checkpoint.get('model_args', {})
        for key, value in model_args.items():
            if source_model_args.get(key, value) != value:
                raise ValueError(
                    f"initialization checkpoint model_args mismatch for {key}: "
                    f"{source_model_args.get(key)!r} != {value!r}"
                )
        source_state = {
            key.removeprefix('_orig_mod.'): value
            for key, value in source_checkpoint['model'].items()
        }
        model.load_state_dict(source_state)
        print(f"initialized model weights from {model_init_checkpoint}")
    elif model_init_source != 'scratch':
        raise ValueError("model_init_source must be scratch or checkpoint")
elif init_from == 'resume':
    ckpt_path = resume_from or os.path.join(out_dir, 'ckpt-latest.pt')
    print(f"Resuming training from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    saved_experiment = checkpoint.get('experiment')
    if bool(saved_experiment) != bool(experiment_record):
        raise ValueError("resume experiment metadata is missing or unexpectedly present")
    if experiment_record:
        if saved_experiment.get('sha256') != experiment_record['sha256']:
            raise ValueError("resume experiment JSON hash does not match the checkpoint")
        if saved_experiment.get('resolved') != experiment_record['resolved']:
            raise ValueError("resume resolved experiment config does not match the checkpoint")
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_kv_head', 'n_embd', 'n_inner', 'mlp_variant', 'rope_theta', 'init_distribution', 'init_std', 'init_residual_scale', 'init_zero_attention_output', 'init_zero_mlp_output', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    tracking_state = checkpoint.get('tracking_state')
# crop down the model block size if desired, using model surgery
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # so that the checkpoint will have the right value
total_model_params = (
    model.validate_num_params(max_model_params)
    if max_model_params
    else model.get_num_params(non_embedding=False)
)
if max_model_params:
    print(
        f"parameter budget: {total_model_params:,} / {max_model_params:,} "
        f"({100 * total_model_params / max_model_params:.2f}%)"
    )
if verify_token_ids and master_process:
    corpus_check.check_token_ids(
        [os.path.join(data_dir, 'train.bin'), os.path.join(data_dir, 'val.bin')],
        model.config.vocab_size,
    )
# Per-token UTF-8 byte lengths for the tokenizer-independent bits-per-byte metric.
token_bytes = (
    bits_per_byte.token_byte_lengths(tokenizer_file, model.config.vocab_size).to(device)
    if tokenizer_file
    else None
)
model.to(device)

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16'))

# optimizer
optimizers = model.configure_optimizers(
    adamw_weight_decay,
    learning_rate,
    (beta1, beta2),
    device_type,
    muon_learning_rate=muon_learning_rate,
    muon_weight_decay=muon_weight_decay,
    muon_momentum=muon_momentum_start,
    muon_adjust_lr_fn=muon_adjust_lr_fn,
)
if init_from == 'resume':
    if 'optimizers' not in checkpoint:
        raise ValueError("checkpoint predates the dual Muon/AdamW optimizer layout")
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(checkpoint['optimizers'][name])
    if train_loader is not None:
        train_loader.load_state_dict(checkpoint['train_loader'])
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# wrap model into DDP container
# PyTorch 2.14's static reducer asserts when the first training backward follows
# the required step-zero evaluation; use the dynamic reducer for this lifecycle.
if ddp:
    model = DDP(
        model,
        device_ids=[ddp_local_rank],
        forward_sync_buffers=False,
        gradient_as_bucket_view=True,
        static_graph=False,
        batched_grad_copy=True,
    )

raw_model = model.module if ddp else model # unwrap DDP container if needed

# Initialize the selected adapter only on the process responsible for logs.
tracker = None
if master_process:
    tracker = create_tracker(
        tracking_backend,
        out_dir=out_dir,
        project=tracking_project,
        name=tracking_run_name,
        experiment=tracking_experiment,
        config=config,
        saved_state=tracking_state if tracking_resume else None,
        initial_step=iter_num,
    )
    if tracker.status_message():
        print(tracker.status_message())

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    bpb = {}
    evaluated_tokens = {}
    raw_model.eval()
    for split in ['train', 'val']:
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        text_nats = torch.zeros((), device=device, dtype=torch.float64)
        text_bytes = torch.zeros((), device=device, dtype=torch.int64)
        valid_tokens = 0
        batches = 0
        eval_loader = None
        if data_sampling == 'sequential':
            eval_loader = SequentialTokenLoader(
                os.path.join(data_dir, f'{split}.bin'),
                batch_size=batch_size,
                block_size=block_size,
                passes=1,
                rank=0,
                world_size=1,
                device=device,
                shuffle=split == 'train' and eval_train_shuffle,
                shuffle_seed=eval_shuffle_seed,
            )
        batch_limit = (
            None
            if split == 'val' and eval_full_val and eval_loader is not None
            else eval_iters
        )
        while batch_limit is None or batches < batch_limit:
            if eval_loader is not None:
                if eval_loader.done:
                    break
                X, Y, batch_tokens = eval_loader.next_batch()
            else:
                X, Y = get_batch(split)
                batch_tokens = X.numel()
            with ctx:
                _, token_losses = raw_model(X, Y, loss_reduction='none')
            token_losses = token_losses.detach().double()
            loss_sum += token_losses.sum()
            if token_bytes is not None:
                nats, num_bytes = bits_per_byte.text_loss_and_bytes(token_losses, Y, token_bytes)
                text_nats += nats
                text_bytes += num_bytes
            valid_tokens += batch_tokens
            batches += 1
        if valid_tokens == 0:
            raise ValueError(f"evaluation split {split!r} produced no valid tokens")
        out[split] = (loss_sum / valid_tokens).item()
        if token_bytes is not None:
            bpb[split] = bits_per_byte.bits_per_byte(text_nats.item(), text_bytes.item())
        evaluated_tokens[split] = valid_tokens
    raw_model.train()
    return out, bpb, evaluated_tokens

# learning rate decay scheduler (cosine with warmup)
def get_lr(it, max_lr, floor_lr):
    return learning_rate_at_step(
        it,
        max_lr,
        floor_lr,
        warmup_iters,
        lr_decay_iters,
        lr_schedule,
        lr_decay_fraction,
    )

def tokens_processed():
    return (
        train_loader.tokens_consumed
        if train_loader is not None
        else iter_num * tokens_per_iter
    )

def atomic_save_checkpoint(checkpoint, path):
    temporary_path = path + '.tmp'
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

def atomic_checkpoint_alias(source, destination):
    temporary_path = destination + '.tmp'
    try:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        try:
            os.link(source, temporary_path)
        except OSError:
            shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

def rotate_step_checkpoints():
    snapshots = []
    for name in os.listdir(out_dir):
        if not name.startswith('ckpt-step-') or not name.endswith('.pt'):
            continue
        step_text = name[len('ckpt-step-'):-len('.pt')]
        if step_text.isdigit():
            snapshots.append((int(step_text), os.path.join(out_dir, name)))
    snapshots.sort()
    for _, path in snapshots[:-checkpoint_keep]:
        os.remove(path)

def tensor_list_l2_norm(tensors):
    squared_norms = [
        torch.linalg.vector_norm(tensor.detach().float()).square()
        for tensor in tensors
    ]
    if not squared_norms:
        return 0.0
    return torch.stack(squared_norms).sum().sqrt().item()

def checkpoint_boundary():
    return checkpoint_interval > 0 and iter_num > 0 and iter_num % checkpoint_interval == 0

def evaluate_and_checkpoint(force_save=False, evaluate=True):
    global best_val_loss
    if not master_process:
        return
    improved = False
    if evaluate:
        losses, bpb, evaluated_tokens = estimate_loss()
        bpb_text = f", val bpb {bpb['val']:.4f}" if bpb else ""
        print(
            f"step {iter_num}: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}{bpb_text} "
            f"(train eval {evaluated_tokens['train']:,} tokens, "
            f"val {evaluated_tokens['val']:,} tokens)"
        )
        if tracker:
            metrics = {
                'eval/train_loss': losses['train'],
                'eval/train_tokens': evaluated_tokens['train'],
                'val/loss': losses['val'],
                'val/perplexity': math.exp(min(losses['val'], 50)),
                'val/tokens': evaluated_tokens['val'],
                'training/tokens_seen': tokens_processed(),
                'lr/muon': optimizers['muon'].param_groups[0]['lr'],
                'lr/adamw': optimizers['adamw'].param_groups[0]['lr'],
                'optimizer/muon_momentum': optimizers['muon'].param_groups[0]['momentum'],
            }
            if bpb:
                metrics['eval/train_bpb'] = bpb['train']
                metrics['val/bpb'] = bpb['val']
            if running_mfu >= 0:
                metrics['mfu_percent'] = running_mfu * 100
            tracker.log_metrics(metrics, step=iter_num)
        improved = losses['val'] < best_val_loss
        if improved:
            best_val_loss = losses['val']
    periodic = checkpoint_boundary()
    if checkpoint_interval > 0:
        should_save = force_save or periodic or (improved and checkpoint_best)
        write_best = improved and checkpoint_best
    else:
        should_save = force_save or improved or always_save_checkpoint
        write_best = improved
    if should_save:
        checkpoint = {
            'model': raw_model.state_dict(),
            'optimizers': {
                name: optimizer.state_dict()
                for name, optimizer in optimizers.items()
            },
            'model_args': model_args,
            'iter_num': iter_num,
            'best_val_loss': best_val_loss,
            'config': config,
            'tokens_processed': tokens_processed(),
            'tracking_state': tracker.state_dict() if tracker else tracking_state,
            'experiment': experiment_record,
        }
        if train_loader is not None:
            checkpoint['train_loader'] = train_loader.state_dict()
        latest_path = os.path.join(out_dir, 'ckpt-latest.pt')
        print(f"saving latest checkpoint to {latest_path}")
        atomic_save_checkpoint(checkpoint, latest_path)
        if write_best:
            atomic_checkpoint_alias(
                latest_path,
                os.path.join(out_dir, 'ckpt-best.pt'),
            )
        if checkpoint_keep and (checkpoint_interval == 0 or periodic or force_save):
            snapshot_path = os.path.join(
                out_dir,
                f'ckpt-step-{iter_num:08d}.pt',
            )
            atomic_checkpoint_alias(latest_path, snapshot_path)
            rotate_step_checkpoints()
        if tracker:
            tracker.checkpoint(iter_num, tokens_processed())

# training loop
t0 = time.time()
local_iter_num = 0 # number of iterations in the lifetime of this process
running_mfu = -1.0

if iter_num % eval_interval == 0:
    evaluate_and_checkpoint()
if eval_only:
    if tracker:
        tracker.finish()
    if ddp:
        destroy_process_group()
    raise SystemExit(0)

while iter_num < max_iters and (train_loader is None or not train_loader.done):
    # Determine and set the independent Muon and auxiliary AdamW rates.
    if decay_lr:
        current_muon_lr = get_lr(iter_num, muon_learning_rate, muon_min_lr)
        current_adamw_lr = get_lr(iter_num, learning_rate, min_lr)
    else:
        current_muon_lr = muon_learning_rate
        current_adamw_lr = learning_rate
    current_muon_momentum = momentum_at_step(
        iter_num,
        muon_momentum_start,
        muon_momentum,
        muon_momentum_warmup_iters,
    )
    for param_group in optimizers['muon'].param_groups:
        param_group['lr'] = current_muon_lr
        param_group['momentum'] = current_muon_momentum
    for param_group in optimizers['adamw'].param_groups:
        param_group['lr'] = current_adamw_lr

    planned_tokens = (
        train_loader.planned_tokens(gradient_accumulation_steps)
        if train_loader is not None
        else tokens_per_iter
    )
    if planned_tokens == 0:
        break

    iteration_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    local_valid_tokens = 0

    # Use sum-reduced losses so masked partial batches and DDP ranks receive
    # the exact same global-token denominator.
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        if train_loader is not None:
            X, Y, batch_tokens = train_loader.next_batch()
        else:
            X, Y = get_batch('train')
            batch_tokens = X.numel()
        with ctx:
            logits, loss_sum = model(X, Y, loss_reduction='sum')
            loss = loss_sum * ddp_world_size / planned_tokens
        scaler.scale(loss).backward()
        iteration_loss_sum += loss_sum.detach().double()
        local_valid_tokens += batch_tokens

    # Unscale both optimizers before applying one global clipping operation.
    grad_norm = None
    if grad_clip != 0.0:
        for optimizer in optimizers.values():
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    measure_update = master_process and iter_num % log_interval == 0
    update_squared_norm = 0.0
    for optimizer in optimizers.values():
        optimizer_params = None
        previous_params = None
        if measure_update:
            optimizer_params = [
                parameter
                for group in optimizer.param_groups
                for parameter in group['params']
            ]
            previous_params = [
                parameter.detach().clone() for parameter in optimizer_params
            ]
        scaler.step(optimizer)
        if previous_params is not None:
            for previous, parameter in zip(previous_params, optimizer_params):
                previous.sub_(parameter.detach())
            optimizer_update_norm = tensor_list_l2_norm(previous_params)
            update_squared_norm += optimizer_update_norm ** 2
    scaler.update()
    param_norm = None
    update_norm = None
    update_ratio = None
    if measure_update:
        param_norm = tensor_list_l2_norm(raw_model.parameters())
        update_norm = math.sqrt(update_squared_norm)
        update_ratio = update_norm / param_norm if param_norm else 0.0
    for optimizer in optimizers.values():
        optimizer.zero_grad(set_to_none=True)

    iter_num += 1
    local_iter_num += 1

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if (iter_num - 1) % log_interval == 0:
        stats = torch.tensor(
            [iteration_loss_sum.item(), local_valid_tokens],
            device=device,
            dtype=torch.float64,
        )
        if ddp:
            torch.distributed.all_reduce(stats)
        if master_process:
            lossf = (stats[0] / stats[1]).item()
            if local_iter_num >= 5:
                mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            print(
                f"iter {iter_num - 1}: loss {lossf:.4f}, "
                f"time {dt * 1000:.2f}ms, mfu {running_mfu * 100:.2f}%, "
                f"param_norm {param_norm:.4f}, update_norm {update_norm:.6f}, "
                f"update_ratio {update_ratio:.3e}"
            )
            if tracker:
                metrics = {
                    'train/loss': lossf,
                    'training/tokens_seen': tokens_processed(),
                    'throughput/tokens_sec': planned_tokens / dt,
                    'lr/muon': current_muon_lr,
                    'lr/adamw': current_adamw_lr,
                    'optimizer/muon_momentum': current_muon_momentum,
                }
                if running_mfu >= 0:
                    metrics['mfu_percent'] = running_mfu * 100
                if grad_norm is not None:
                    metrics['optimizer/gradient_norm'] = grad_norm.item()
                metrics['optimizer/param_norm'] = param_norm
                metrics['optimizer/update_norm'] = update_norm
                metrics['optimizer/update_ratio'] = update_ratio
                tracker.log_metrics(metrics, step=iter_num)

    if iter_num % eval_interval == 0:
        evaluate_and_checkpoint()
    elif checkpoint_boundary():
        evaluate_and_checkpoint(evaluate=False)

# Always leave a resumable checkpoint exactly at the terminal loader state.
evaluate_and_checkpoint(force_save=True)

if tracker:
    tracker.finish()

if ddp:
    destroy_process_group()
