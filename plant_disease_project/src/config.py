import os
from pathlib import Path

FAST = os.getenv('DL_FAST', '0') == '1'

SEED = 42
RUN_SEEDS = [42] if FAST else [42, 43, 44, 45, 46]
EPOCHS = 2 if FAST else 30
BATCH_SIZE = 32
IMAGE_SIZE = 224
NUM_WORKERS = int(os.getenv('DL_WORKERS', '4'))
WEIGHT_DECAY = 1e-4
MAX_ATTEMPTS = 3
PATIENCE = 8
WARMUP_EPOCHS = 1
GRAD_CLIP = 1.0
USE_AMP = True
BATCH_LOG_EVERY = 20
HEAVY_EVERY = 1 if FAST else 5
MAX_TRACKED_LAYERS = 24
WATCH_MODEL = True
UPLOAD_CHECKPOINTS = True
SKIP_COMPLETED = True
VAL_SIZE = 0.15
TEST_SIZE = 0.15

WANDB_PROJECT = os.getenv('WANDB_PROJECT', 'plant-disease-deep-learning')
WANDB_ENTITY = os.getenv('WANDB_ENTITY') or None
WANDB_MODE = os.getenv('WANDB_MODE', 'online')

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EXPERIMENTS = [
    dict(name='E0a_mlp', arch='mlp', pretrained=False, freeze=False, aug=False, lr=1e-3, wce=False, image_size=32),
    dict(name='E0b_simplecnn', arch='simplecnn', pretrained=False, freeze=False, aug=False, lr=1e-3, wce=False, image_size=128),
    dict(name='E1_resnet18_scratch', arch='resnet18', pretrained=False, freeze=False, aug=False, lr=1e-3, wce=False, image_size=224),
    dict(name='E2_resnet18_frozen', arch='resnet18', pretrained=True, freeze=True, aug=True, lr=1e-3, wce=False, image_size=224),
    dict(name='E3_resnet18_fullft', arch='resnet18', pretrained=True, freeze=False, aug=True, lr=1e-4, wce=False, image_size=224),
    dict(name='E4_resnet18_fullft_wce', arch='resnet18', pretrained=True, freeze=False, aug=True, lr=1e-4, wce=True, image_size=224),
    dict(name='E5_effnetb0_scratch', arch='efficientnet_b0', pretrained=False, freeze=False, aug=False, lr=1e-3, wce=False, image_size=224),
    dict(name='E6_effnetb0_frozen', arch='efficientnet_b0', pretrained=True, freeze=True, aug=True, lr=1e-3, wce=False, image_size=224),
    dict(name='E7_effnetb0_fullft', arch='efficientnet_b0', pretrained=True, freeze=False, aug=True, lr=1e-4, wce=False, image_size=224),
    dict(name='E8_effnetb0_fullft_wce', arch='efficientnet_b0', pretrained=True, freeze=False, aug=True, lr=1e-4, wce=True, image_size=224),
]

EXPERIMENT_BY_NAME = {e['name']: e for e in EXPERIMENTS}


def find_root():
    cwd = Path.cwd()
    if cwd.name == 'notebooks':
        return cwd.parent
    if (cwd / 'src').exists():
        return cwd
    return cwd


def output_dirs(root):
    dirs = {
        'outputs': root / 'outputs',
        'figures': root / 'outputs' / 'figures',
        'checkpoints': root / 'checkpoints',
        'data': root / 'data',
        'predictions': root / 'outputs' / 'test_predictions',
        'histories': root / 'outputs' / 'histories',
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs
