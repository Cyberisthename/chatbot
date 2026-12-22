RUN_TRAINING = True  # The preflight ALWAYS runs first and fails closed; set False for a preflight-only session.
LOCAL_CPU_PREFLIGHT = False  # box fixture only; can never train on CPU.
INPUT_ROOT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/jarvis_human_sft2_output")
HOURS = 3.75  # TOTAL stage cap incl. evals; 10 min reserve. Normally ends after <=2 passes or early stop.
EPOCHS = 2
BATCH = 2
ACCUM = 16
CTX = 512
LR = 2e-5  # lower than round 1 (3e-5): continuing from an already-SFT'd checkpoint
REPLAY_ROUND1 = 4000  # fixed hash-seeded subset of round-1 TRAIN examples mixed in (anti-forgetting)
SEED = 4242
EXPECTED_SFT2_MANIFEST = '__FILLED_BY_BUILD__'
