# PATCH: Mengatasi bug WMI hang di Python 3.14
import platform
def safe_win32_ver(release=None, version=None, csd=None, ptype=None):
    return ('10', '10.0.19045', '', 'Multiprocessor Free')
platform.win32_ver = safe_win32_ver

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from insightface.app import FaceAnalysis

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR = Path("known_faces")
TEST_GENUINE_DIR = Path("test_genuine")

# ============================================================
# INISIALISASI MODEL
# ============================================================
print("Memuat model...")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

def get_embedding(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    faces = app.get(img)
    if not faces:
        return None
    face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
    return face.embedding / np.linalg.norm(face.embedding)

# ============================================================
# AMBIL FOTO VICHRAS
# ============================================================
vichras_dir = KNOWN_FACES_DIR / "Vichras"
vichras_enroll = sorted([p for p in vichras_dir.iterdir()
                         if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

vichras_test = [TEST_GENUINE_DIR / "1.jpg", TEST_GENUINE_DIR / "2.jpg"]

print(f"Foto enrollment Vichras: {len(vichras_enroll)}")
print(f"Foto test Vichras: {len(vichras_test)}")

# ============================================================
# UJI DENGAN BERBAGAI JUMLAH ENROLLMENT
# ============================================================
sizes = [1, 3, 5, 8]
results = {}

print("\n" + "=" * 50)
print("HASIL FA2:")
print("=" * 50)

for size in sizes:
    enroll_photos = vichras_enroll[:size]
    embeddings = []
    for p in enroll_photos:
        e = get_embedding(p)
        if e is not None:
            embeddings.append(e)

    if not embeddings:
        print(f"  {size} foto: GAGAL")
        continue

    mean_emb = np.stack(embeddings).mean(axis=0)
    mean_emb = mean_emb / np.linalg.norm(mean_emb)

    test_sims = []
    for tp in vichras_test:
        te = get_embedding(tp)
        if te is not None:
            sim = float(np.dot(te, mean_emb))
            test_sims.append(round(sim, 4))

    if test_sims:
        results[size] = {
            "mean": np.mean(test_sims),
            "std": np.std(test_sims),
            "min": min(test_sims),
            "max": max(test_sims),
            "sims": test_sims
        }
        print(f"  {size} foto -> mean: {np.mean(test_sims):.4f} "
              f"(+/-{np.std(test_sims):.4f}) | detail: {test_sims}")

# ============================================================
# PLOT
# ============================================================
if results:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = list(results.keys())
    means = [results[k]["mean"] for k in x]
    stds = [results[k]["std"] for k in x]

    bars = ax.bar([str(s) for s in x], means, yerr=stds, capsize=8,
                  color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
    ax.axhline(y=0.45, color='red', linestyle='--', linewidth=2, label='Threshold = 0.45')
    ax.set_xlabel("Jumlah Foto Enrollment", fontsize=12)
    ax.set_ylabel("Rata-rata Cosine Similarity", fontsize=12)
    ax.set_title("FA2: Enrollment Size vs Recognition Accuracy\n(Target: Vichras)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.008, f"{m:.4f}", ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig("FA2_enrollment_size.png", dpi=150)
    plt.show()
    print("\nPlot FA2 disimpan ke: FA2_enrollment_size.png")
else:
    print("\nTidak ada data untuk diplot")