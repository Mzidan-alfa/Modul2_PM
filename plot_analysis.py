"""
Script plot untuk Tugas Analisis FA1 dan FA2.
Menggunakan data dari analysis_data.json.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
from insightface.app import FaceAnalysis
import pickle

# ============================================================
# MUAT DATA
# ============================================================
with open("analysis_data.json", "r") as f:
    data = json.load(f)

genuine = data["fa1_genuine"]
impostor = data["fa1_impostor"]
fa5 = data["fa5_latency"]

# ============================================================
# FA1: PLOT DISTRIBUSI COSINE SIMILARITY
# ============================================================
gen_sims = [g["similarity"] for g in genuine]
imp_sims = [i["similarity"] for i in impostor]

# Cari threshold optimal (titik tumpang tindih minimum)
bins = np.linspace(-0.2, 1.0, 100)
hist_g, _ = np.histogram(gen_sims, bins=bins, density=True)
hist_i, _ = np.histogram(imp_sims, bins=bins, density=True)
overlap = np.minimum(hist_g, hist_i)
optimal_idx = np.argmax(overlap)
optimal_tau = bins[optimal_idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Histogram
axes[0].hist(gen_sims, bins=12, alpha=0.7, color='green',
             label=f'Genuine (n={len(gen_sims)})', density=True, edgecolor='darkgreen')
axes[0].hist(imp_sims, bins=12, alpha=0.7, color='red',
             label=f'Impostor (n={len(imp_sims)})', density=True, edgecolor='darkred')
axes[0].axvline(x=0.45, color='blue', linestyle='--', linewidth=2, label='Threshold τ=0.45')
axes[0].axvline(x=optimal_tau, color='purple', linestyle=':', linewidth=2,
                label=f'Max overlap τ≈{optimal_tau:.2f}')
axes[0].set_xlabel("Cosine Similarity", fontsize=12)
axes[0].set_ylabel("Density", fontsize=12)
axes[0].set_title("FA1: Distribusi Cosine Similarity\nGenuine vs Impostor", fontsize=13)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Tambahkan statistik
textstr = (f'Genuine:  mean={np.mean(gen_sims):.3f}, std={np.std(gen_sims):.3f}\n'
           f'Impostor: mean={np.mean(imp_sims):.3f}, std={np.std(imp_sims):.3f}')
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
axes[0].text(0.02, 0.97, textstr, transform=axes[0].transAxes, fontsize=9,
             verticalalignment='top', bbox=props)

# Plot 2: Scatter per pasangan
colors_gen = []
for g in genuine:
    if g["predicted"] == "Vichras":
        colors_gen.append('blue')
    elif g["predicted"] == "Bambang":
        colors_gen.append('orange')
    else:
        colors_gen.append('gray')

scatter_gen = axes[1].scatter(range(len(gen_sims)), gen_sims, c=colors_gen, s=120,
                               marker='o', edgecolors='black', linewidth=1, zorder=5, label='Genuine')
scatter_imp = axes[1].scatter(range(len(gen_sims), len(gen_sims) + len(imp_sims)), imp_sims,
                               c='red', s=40, marker='x', alpha=0.6, label='Impostor')
axes[1].axhline(y=0.45, color='blue', linestyle='--', linewidth=2, label='Threshold τ=0.45')
axes[1].set_xlabel("Sample Index", fontsize=12)
axes[1].set_ylabel("Cosine Similarity", fontsize=12)
axes[1].set_title("FA1: Scatter Plot Per Sampel\n(Biru=Vichras, Orange=Bambang)", fontsize=13)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

# Label nama file di genuine
for i, g in enumerate(genuine):
    axes[1].annotate(g["file"], (i, g["similarity"]), textcoords="offset points",
                     xytext=(0, 10), fontsize=8, ha='center', color='black')

plt.tight_layout()
plt.savefig("FA1_threshold_sensitivity.png", dpi=150)
plt.show()
print("✅ Plot FA1 disimpan ke: FA1_threshold_sensitivity.png")

# ============================================================
# FA2: ENROLLMENT SIZE VS ACCURACY (menggunakan Vichras)
# ============================================================
print("\n" + "=" * 60)
print("FA2: Enrollment Size vs Accuracy (Target: Vichras)")
print("=" * 60)

# Karena data FA2 kosong (Agus tidak punya foto di test_genuine),
# kita lakukan FA2 manual untuk Vichras
KNOWN_FACES_DIR = Path("known_faces")
TEST_GENUINE_DIR = Path("test_genuine")
DB_PATH = "face_db.pkl"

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

# Foto enrollment Vichras
vichras_dir = KNOWN_FACES_DIR / "Vichras"
vichras_photos = sorted([p for p in vichras_dir.iterdir()
                         if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
print(f"Foto enrollment Vichras: {len(vichras_photos)}")

# Foto test Vichras (dari test_genuine yang predicted Vichras)
vichras_test_photos = [TEST_GENUINE_DIR / g["file"] for g in genuine
                       if g["predicted"] == "Vichras"]
print(f"Foto test Vichras: {len(vichras_test_photos)}")

if len(vichras_photos) >= 3 and len(vichras_test_photos) >= 1:
    max_enroll = min(8, len(vichras_photos))
    sizes = sorted(list(set([1, 3, 5, max_enroll])))
    fa2_data = {}

    for size in sizes:
        enroll = vichras_photos[:size]
        embeds = []
        for p in enroll:
            e = get_embedding(p)
            if e is not None:
                embeds.append(e)

        if not embeds:
            continue

        mean_emb = np.stack(embeds).mean(axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        test_sims = []
        for tp in vichras_test_photos:
            te = get_embedding(tp)
            if te is not None:
                sim = float(np.dot(te, mean_emb))
                test_sims.append(round(sim, 4))

        if test_sims:
            fa2_data[size] = {
                "mean": np.mean(test_sims),
                "std": np.std(test_sims),
                "min": min(test_sims),
                "max": max(test_sims),
                "n": len(test_sims)
            }
            print(f"  Enrollment {size} foto → mean: {np.mean(test_sims):.4f} "
                  f"(±{np.std(test_sims):.4f}) dari {len(test_sims)} test foto")

    # Plot FA2
    if fa2_data:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = list(fa2_data.keys())
        means = [fa2_data[k]["mean"] for k in x]
        stds = [fa2_data[k]["std"] for k in x]

        bars = ax.bar([str(s) for s in x], means, yerr=stds, capsize=8,
                      color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.axhline(y=0.45, color='red', linestyle='--', linewidth=2, label='Threshold τ=0.45')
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
        print("\n✅ Plot FA2 disimpan ke: FA2_enrollment_size.png")
else:
    print("❌ Data tidak cukup untuk FA2")