"""Tek görüntü çıkarımı (GUI ve komut satırı için ortak)."""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import ARTIFACTS, NUM_CLASSES
from .data import make_transforms
from .explain import GradCAM, overlay_heatmap
from .model import build_model, gradcam_layer
from .ood import forward_all, mahalanobis_score, scores_from_logits


class Predictor:
    def __init__(self, run: str | None = None, device: str = "auto"):
        import threading
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.lock = threading.Lock()          # canlı tahmin iş parçacığı ile Grad-CAM çakışmasın
        if run is None:
            f = ARTIFACTS / "best_run.txt"
            if not f.exists():
                raise FileNotFoundError("Eğitilmiş model yok. Önce: python -m src.train --run <ad>")
            run = f.read_text(encoding="utf-8").strip()
        ck = ARTIFACTS / run / "best.pt"
        if not ck.exists():
            raise FileNotFoundError(f"Checkpoint yok: {ck}")
        state = torch.load(ck, map_location="cpu")
        self.run = run
        self.device = torch.device(device)
        self.model_name = state["model"]
        self.class_names = state["class_names"]
        self.img_size = state["img_size"]
        self.model = build_model(self.model_name, len(self.class_names), pretrained=False)
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device).eval()
        self.tf = make_transforms(self.img_size, train=False)
        # 'Tanımıyorum' kalibrasyonu (python -m src.ood ile üretilir); yoksa red kapalı
        self.ood = None
        self.reject_enabled = True
        f = ARTIFACTS / run / "ood.json"
        if f.exists():
            import json
            self.ood = json.loads(f.read_text(encoding="utf-8"))
            if self.ood["method"] == "mahalanobis":
                z = np.load(ARTIFACTS / run / "ood_stats.npz")
                self._mu, self._prec = z["mu"], z["prec"]

    def _tensor(self, img: Image.Image) -> torch.Tensor:
        return self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, img: Image.Image, topk: int = 3):
        probs = torch.softmax(self.model(self._tensor(img)), 1)[0].cpu().numpy()
        idx = np.argsort(-probs)[:topk]
        return [(self.class_names[i], float(probs[i])) for i in idx]

    @torch.no_grad()
    def analyze(self, img: Image.Image, topk: int = 3) -> dict:
        """Tahmin + 'bu yemeklerden biri mi?' kararı.

        known=False  -> arayüz 'Tanımıyorum' der (skor eşiğin altında).
        score/threshold: seçilen OOD skoru (yüksek = tanıdık).
        """
        with self.lock:
            lg, feat = forward_all(self.model, self.model_name, self._tensor(img))
        lg = lg.cpu().numpy()
        probs = torch.softmax(torch.from_numpy(lg), 1)[0].numpy()
        idx = np.argsort(-probs)[:topk]
        out = {"top": [(self.class_names[i], float(probs[i])) for i in idx],
               "known": True, "score": None, "threshold": None, "method": None}
        if self.ood and self.reject_enabled:
            m = self.ood["method"]
            sc = scores_from_logits(lg)
            if m == "mahalanobis":
                sc["mahalanobis"] = mahalanobis_score(feat.cpu().numpy(), self._mu, self._prec)
            thr = self.ood["tradeoff"][f"{self.ood['retention_target']:.2f}"]["threshold"] \
                if "tradeoff" in self.ood else self.ood["threshold"]
            out.update(score=float(sc[m][0]), threshold=float(thr), method=m,
                       known=bool(sc[m][0] >= thr))
        return out

    def gradcam(self, img: Image.Image, class_idx: int | None = None, max_side: int = 1100) -> Image.Image:
        """Isı haritasını YÜKSEK ÇÖZÜNÜRLÜKLÜ özgün görüntünün üstüne bindirir.

        Ağ 160/224 px'lik merkez kırpmayı görür; ısı haritası bu kırpmanın özgün
        görüntüdeki karşılığına bikübik büyütülerek yerleştirilir. Kırpma dışında
        kalan bölgede ısı yoktur (ağ orayı görmedi) — görüntü olduğu gibi kalır.
        """
        import numpy as np
        from matplotlib import colormaps
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            r = max_side / max(rgb.size)
            rgb = rgb.resize((round(rgb.width * r), round(rgb.height * r)), Image.LANCZOS)
        def run_cam():
            cam_obj = GradCAM(self.model, gradcam_layer(self.model, self.model_name))
            try:
                return cam_obj(self._tensor(img), class_idx)
            finally:
                cam_obj.close()
        with self.lock:
            try:
                cam = run_cam()
            except Exception:  # noqa: BLE001  (örn. MPS'te desteklenmeyen işlem) -> CPU'ya dön
                self.device = torch.device("cpu")
                self.model.to(self.device)
                cam = run_cam()
        w, h = rgb.size
        s = round(self.img_size * 1.14)
        sc = s / min(w, h)                       # özgün -> yeniden boyutlanmış
        rw, rh = max(1, round(w * sc)), max(1, round(h * sc))
        l, t = (rw - self.img_size) // 2, (rh - self.img_size) // 2
        x0, y0 = l / sc, t / sc                  # kırpmanın özgün koordinatları
        cw = ch = self.img_size / sc
        cam_big = Image.fromarray(np.uint8(cam * 255)).resize(
            (max(1, round(cw)), max(1, round(ch))), Image.BICUBIC)
        full = np.zeros((h, w), np.float32)
        ox, oy = int(round(x0)), int(round(y0))
        arr = np.asarray(cam_big, np.float32) / 255.0
        ys, xs = max(0, oy), max(0, ox)
        ye, xe = min(h, oy + arr.shape[0]), min(w, ox + arr.shape[1])
        full[ys:ye, xs:xe] = arr[ys - oy:ye - oy, xs - ox:xe - ox]
        heat = colormaps["jet"](full)[..., :3]
        base = np.asarray(rgb, np.float32) / 255.0
        alpha = (0.55 * np.clip((full - 0.18) / 0.82, 0, 1))[..., None]   # düşük ısıda görüntü korunur
        mix = (1 - alpha) * base + alpha * heat
        return Image.fromarray(np.uint8(np.clip(mix, 0, 1) * 255))


_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
       "Chrome/124.0 Safari/537.36")


_BOT_UA = "turk-yemek-tanima/1.0 (student course project; python-urllib)"


def _fetch(url: str, referer: str | None = None) -> tuple[bytes, str]:
    """Önce tarayıcı kimliğiyle dener; 403/429 gelirse (örn. Wikimedia sahte tarayıcıyı engeller)
    dürüst bir istemci kimliğiyle yeniden dener."""
    import urllib.error
    last = None
    for ua in (_UA, _BOT_UA):
        hdr = {"User-Agent": ua, "Accept": "image/avif,image/webp,image/*,text/html;q=0.8,*/*;q=0.5"}
        if referer:
            hdr["Referer"] = referer
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=20) as r:
                return r.read(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (403, 429):
                raise
    raise last


def _image_from_html(html: str, base: str) -> str | None:
    """Sayfa adresi yapıştırıldıysa og:image / twitter:image / ilk büyük <img> adresini bulur."""
    import re
    from urllib.parse import urljoin
    for pat in (r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]*content=["\']([^"\']+)',
                r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\']',
                r'<img[^>]+src=["\']([^"\']+\.(?:jpe?g|png|webp))["\']'):
        m = re.search(pat, html, re.I)
        if m:
            return urljoin(base, m.group(1).replace("&amp;", "&"))
    return None


def load_image(src: str) -> Image.Image:
    """Dosya yolu ya da http(s) URL'den görüntü açar. Sayfa adresi verilirse sayfadaki ana görseli bulur."""
    if not src.startswith(("http://", "https://")):
        return Image.open(src).convert("RGB")
    data, ctype = _fetch(src)
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # noqa: BLE001
        pass
    head = data[:300].lstrip().lower()
    if "html" in ctype.lower() or head.startswith((b"<!doctype", b"<html", b"<")):
        img_url = _image_from_html(data.decode("utf-8", "ignore"), src)
        if img_url:
            data2, _ = _fetch(img_url, referer=src)
            try:
                return Image.open(io.BytesIO(data2)).convert("RGB")
            except Exception:  # noqa: BLE001
                pass
        raise ValueError("Bu adres bir web sayfası, görüntü değil. Görüntüye sağ tıklayıp "
                         "«Görüntü adresini kopyala» deyin (adres .jpg/.png/.webp biter), ya da görüntüyü "
                         "kopyalayıp «Panodan yapıştır» kullanın.")
    raise ValueError(f"Görüntü biçimi okunamadı (Content-Type: {ctype or 'bilinmiyor'}, {len(data)} bayt). "
                     "AVIF/HEIC olabilir; görüntüyü kopyalayıp «Panodan yapıştır» deneyin.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python -m src.predict <dosya_ya_da_url> [run_adı]")
        raise SystemExit(1)
    p = Predictor(sys.argv[2] if len(sys.argv) > 2 else None)
    for name, pr in p.predict(load_image(sys.argv[1])):
        print(f"{name:18s} {pr*100:5.1f}%")
