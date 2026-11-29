"""Central config. Benign Pfam families stand in for the 'screened' class (no hazardous data is used)."""
FAMILIES = {
    "globin": "PF00042",
    "thioredoxin": "PF00085",
    "cytochrome_c": "PF00034",
    "rrm": "PF00076",
    "response_regulator": "PF00072",
}
MODEL_ID = "nferruz/ProtGPT2"
CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
MAX_LEN = 400          # residues kept per sequence
DEVICE = "cuda:0"      # run with CUDA_VISIBLE_DEVICES=1 (GPU0 reserved for other experiments)
SEED = 0
