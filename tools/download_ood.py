"""'Tanımıyorum' ölçümü için yemek-dışı / listede-olmayan görüntü kümelerini indirir (data/ood/).
CIFAR-10 test, Tiny-ImageNet doğrulama, Oxford-Flowers test, Food-101 doğrulama (2 parça, ~840 MB)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download

from src.config import ROOT

FILES = [("uoft-cs/cifar10", "plain_text/test-00000-of-00001.parquet"),
         ("zh-plus/tiny-imagenet", "data/valid-00000-of-00001-70d52db3c749a935.parquet"),
         ("nelorth/oxford-flowers", "data/test-00000-of-00001-96eeec628415add6.parquet"),
         ("ethz/food101", "data/validation-00000-of-00003.parquet"),
         ("ethz/food101", "data/validation-00001-of-00003.parquet")]

for rid, f in FILES:
    print(hf_hub_download(rid, f, repo_type="dataset", local_dir=str(ROOT / "data" / "ood" / rid.split("/")[1])))
