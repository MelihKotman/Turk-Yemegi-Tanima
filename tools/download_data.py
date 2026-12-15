"""TurkishFoods-25'i Hugging Face'ten data/raw altına indirir (~116 MB).

Veri bu depoda YER ALMAZ (telif/lisans belirsiz: görüntüler web kaynaklı).
Atıf: Kayıkçı Ş., Başol Y., Dörter E. (2019) 'Classification of Turkish cuisine
with deep learning on mobile platform', UBMK 2019.
"""
from pathlib import Path

from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parent.parent
snapshot_download(repo_id="yunusserhat/TurkishFoods-25", repo_type="dataset",
                  local_dir=root / "data" / "raw")
print("Tamam:", root / "data" / "raw")
