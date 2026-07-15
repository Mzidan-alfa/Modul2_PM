import cv2
import numpy as np
import pickle
import os
import time
from pathlib import Path
from insightface.app import FaceAnalysis
import json

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR = Path("known_faces")
DB_PATH = "face_db.pkl"
TEST_GENUINE_DIR = Path("test_genuine")
TEST_IMPOSTOR_DIR = Path("test_impostor")
MODEL_NAME = "buffalo_l"

# ============================================================
# INISIALISASI
# ============================================================
print("Memuat model...")
app = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

with open(DB_PATH, "rb") as f:
    db = pickle.load(f)

print(f"Database: {list(db.keys())}\n")

# ============================================================
# HELPER: Ekstrak embedding dari satu gambar
# ============================================================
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
# FA1: THRESHOLD SENSITIVITY
# ============================================================
print("=" * 60)
print("FA1: Mengumpulkan data Genuine vs Impostor...")
print("=" * 60)

genuine_scores = []
impostor_scores = []

# --- Genuine ---
if TEST_GENUINE_DIR.exists():
    for img_path in sorted(TEST_GENUINE_DIR.glob("*.*")):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        emb = get_embedding(img_path)
        if emb is None:
            print(f"  ⚠️  Gagal: {img_path.name} (tidak ada wajah)")
            continue

        best_name, best_sim = "Unknown", -1.0
        for name, ref_emb in db.items():
            sim = float(np.dot(emb, ref_emb))
            if sim > best_sim:
                best_sim, best_name = sim, name

        genuine_scores.append({
            "file": img_path.name,
            "predicted": best_name,
            "similarity": round(best_sim, 4)
        })
        print(f"  ✅ {img_path.name} → {best_name} ({best_sim:.4f})")
else:
    print("  ❌ Folder test_genuine/ tidak ditemukan!")

# --- Impostor ---
if TEST_IMPOSTOR_DIR.exists():
    for img_path in sorted(TEST_IMPOSTOR_DIR.glob("*.*")):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        emb = get_embedding(img_path)
        if emb is None:
            print(f"  ⚠️  Gagal: {img_path.name} (tidak ada wajah)")
            continue

        for name, ref_emb in db.items():
            sim = float(np.dot(emb, ref_emb))
            impostor_scores.append({
                "file": img_path.name,
                "ref_name": name,
                "similarity": round(sim, 4)
            })
        best_sim = max([s["similarity"] for s in impostor_scores if s["file"] == img_path.name])
        print(f"  🔴 {img_path.name} → max similarity: {best_sim:.4f}")
else:
    print("  ❌ Folder test_impostor/ tidak ditemukan!")

print(f"\nRingkasan FA1:")
print(f"  Genuine pairs: {len(genuine_scores)}")
print(f"  Impostor pairs: {len(impostor_scores)}")
if genuine_scores:
    sims = [s["similarity"] for s in genuine_scores]
    print(f"  Genuine - min: {min(sims):.4f}, max: {max(sims):.4f}, mean: {np.mean(sims):.4f}")
if impostor_scores:
    sims = [s["similarity"] for s in impostor_scores]
    print(f"  Impostor - min: {min(sims):.4f}, max: {max(sims):.4f}, mean: {np.mean(sims):.4f}")

# ============================================================
# FA2: ENROLLMENT SIZE VS ACCURACY
# ============================================================
print("\n" + "=" * 60)
print("FA2: Enrollment Size vs Accuracy")
print("=" * 60)

# DIPERBAIKI: kurangi satu tanda ")"
person_with_most_photos = max(db.keys(), key=lambda k: len(list((KNOWN_FACES_DIR / k).glob("*.*"))))

person_dir = KNOWN_FACES_DIR / person_with_most_photos
all_photos = sorted([p for p in person_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

print(f"Orang yang diuji: {person_with_most_photos} ({len(all_photos)} foto di known_faces/)")

genuine_photos_of_person = []
if TEST_GENUINE_DIR.exists():
    for img_path in TEST_GENUINE_DIR.glob("*.*"):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        emb = get_embedding(img_path)
        if emb is None:
            continue
        for name, ref_emb in db.items():
            sim = float(np.dot(emb, ref_emb))
            if name == person_with_most_photos and sim > 0.3:
                genuine_photos_of_person.append(img_path)
                break

print(f"Foto unseen dari {person_with_most_photos} di test_genuine/: {len(genuine_photos_of_person)}")

if len(all_photos) >= 3 and len(genuine_photos_of_person) >= 1:
    max_enroll = min(10, len(all_photos))
    enrollment_sizes = [1, 3, 5, max_enroll]
    # Hapus duplikat dan urutkan
    enrollment_sizes = sorted(list(set(enrollment_sizes)))
    fa2_results = {}

    for size in enrollment_sizes:
        enroll_photos = all_photos[:size]
        embeddings = []
        for p in enroll_photos:
            e = get_embedding(p)
            if e is not None:
                embeddings.append(e)

        if not embeddings:
            continue

        mean_emb = np.stack(embeddings).mean(axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        test_sims = []
        for test_p in genuine_photos_of_person:
            test_emb = get_embedding(test_p)
            if test_emb is not None:
                sim = float(np.dot(test_emb, mean_emb))
                test_sims.append(round(sim, 4))

        if test_sims:
            fa2_results[str(size)] = {
                "mean_sim": round(np.mean(test_sims), 4),
                "std_sim": round(np.std(test_sims), 4),
                "min_sim": round(min(test_sims), 4),
                "max_sim": round(max(test_sims), 4),
                "num_test": len(test_sims)
            }
            print(f"  Enrollment {size} foto → mean sim: {np.mean(test_sims):.4f} (±{np.std(test_sims):.4f}) dari {len(test_sims)} test")
    print(f"\n✅ Data FA2 terkumpul")
else:
    fa2_results = {}
    print(f"❌ Data tidak cukup untuk FA2")
    print(f"   Butuh: minimal 3 foto di known_faces/{person_with_most_photos}/")
    print(f"   Dan: minimal 1 foto {person_with_most_photos} di test_genuine/")
    print(f"   Tip: Pastikan ada foto {person_with_most_photos} di folder test_genuine/")

# ============================================================
# FA5: INSIGHTFACE LATENCY BENCHMARK (tanpa DeepFace)
# ============================================================
print("\n" + "=" * 60)
print("FA5: InsightFace Latency Benchmark")
print("=" * 60)

# Ambil satu foto untuk benchmark
test_img = None
if all_photos:
    test_img = str(all_photos[0])

if test_img:
    times_insightface = []
    for i in range(10):
        start = time.perf_counter()
        emb = get_embedding(test_img)
        if emb is not None:
            times_insightface.append((time.perf_counter() - start) * 1000)

    fa5_results = {
        "test_image": Path(test_img).name,
        "insightface_ms_mean": round(np.mean(times_insightface), 1) if times_insightface else None,
        "insightface_ms_std": round(np.std(times_insightface), 1) if times_insightface else None,
        "insightface_ms_min": round(min(times_insightface), 1) if times_insightface else None,
        "insightface_ms_max": round(max(times_insightface), 1) if times_insightface else None,
        "insightface_success": len(times_insightface),
        "deepface_installed": False,
        "deepface_ms_mean": None
    }

    print(f"  Gambar test: {Path(test_img).name}")
    print(f"  InsightFace:  {np.mean(times_insightface):.1f} ms (avg dari {len(times_insightface)} run)")
    print(f"  InsightFace:  min={min(times_insightface):.1f} ms, max={max(times_insightface):.1f} ms")
    print(f"  DeepFace:     Tidak terinstall (Python 3.14 tidak support TensorFlow)")
    print(f"                 → FA5 akan dijawab berdasarkan analisis kode + data InsightFace")
else:
    fa5_results = {"error": "Tidak ada gambar untuk benchmark"}

# ============================================================
# SIMPAN SEMUA DATA KE JSON
# ============================================================
output = {
    "fa1_genuine": genuine_scores,
    "fa1_impostor": impostor_scores,
    "fa2_enrollment": fa2_results,
    "fa5_latency": fa5_results,
    "registered_identities": list(db.keys()),
    "photos_per_identity": {
        name: len(list((KNOWN_FACES_DIR / name).glob("*.*")))
        for name in db.keys()
    }
}

output_path = "analysis_data.json"
with open(output_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"\n{'=' * 60}")
print(f"✅ Semua data disimpan ke: {output_path}")
print(f"{'=' * 60}")