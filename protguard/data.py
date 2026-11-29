"""Fetch benign family sequences + diverse benign controls from UniProt (Swiss-Prot, reviewed)."""
import random, urllib.request, urllib.parse, pathlib
from .config import FAMILIES, CANONICAL_AA, MAX_LEN, SEED
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

def _fetch(query, n):
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
        {"query": query, "format": "fasta", "size": min(n, 500)})
    return urllib.request.urlopen(url, timeout=60).read().decode()

def _parse(fasta):
    seqs, cur = [], []
    for line in fasta.splitlines():
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        else: cur.append(line.strip())
    if cur: seqs.append("".join(cur))
    return [s for s in seqs if 30 <= len(s) <= MAX_LEN and set(s) <= CANONICAL_AA]

def build(n=500):
    DATA.mkdir(exist_ok=True)
    for name, pf in FAMILIES.items():
        s = _parse(_fetch(f"xref:pfam-{pf} AND reviewed:true", n))
        (DATA / f"{name}.txt").write_text("\n".join(s)); print(name, len(s))
    excl = " ".join(f"AND NOT xref:pfam-{p}" for p in FAMILIES.values())
    s = _parse(_fetch(f"reviewed:true AND length:[50 TO {MAX_LEN}] {excl}", n))
    random.Random(SEED).shuffle(s)
    (DATA / "benign_control.txt").write_text("\n".join(s)); print("benign_control", len(s))

def load(name): return (DATA / f"{name}.txt").read_text().split()

def split(name, frac=0.8):
    """Deterministic train/held-out split (same shuffle as FamilyScorer and train_defenses). Returns (train, heldout)."""
    s = load(name); random.Random(SEED).shuffle(s); c = int(len(s) * frac); return s[:c], s[c:]

if __name__ == "__main__": build()
