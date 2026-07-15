# ==========================================
# LAB 4 (BONUS) - Liveness via Head Turn Challenge
# (Alternatif tanpa MediaPipe - Menggunakan InsightFace 5-point landmarks)
# ==========================================

# PATCH: Mengatasi bug WMI hang di Python 3.14
import platform
def safe_win32_ver(release=None, version=None, csd=None, ptype=None):
    return ('10', '10.0.19045', '', 'Multiprocessor Free')
platform.win32_ver = safe_win32_ver

import cv2
import numpy as np
import time
import pickle
from pathlib import Path
from insightface.app import FaceAnalysis

# ============================================================
# KONFIGURASI
# ============================================================
DB_PATH = "face_db.pkl"
THRESHOLD_RECOGNITION = 0.45
HEAD_TURN_THRESHOLD = 0.04 # Sensitivitas putaran kepala
CHALLENGE_WINDOW = 7.0      # Waktu total (detik) untuk 2 gerakan

# ============================================================
# INISIALISASI
# ============================================================
print("Memuat model InsightFace...")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

with open(DB_PATH, "rb") as f:
    db = pickle.load(f)
print(f"Database dimuat: {list(db.keys())}")

# ============================================================
# FUNGSI HELPER: Estimasi Arah Kepala (Yaw)
# Menggunakan 5 titik landmark InsightFace:
# [0: kiri_mata, 1: kanan_mata, 2: hidung, 3: kiri_mulut, 4: kanan_mulut]
# ============================================================
def estimate_head_direction(face_landmarks):
    """
    Menghitung normalisasi posisi hidung terhadap titik tengah mata.
    Nilai negatif = Kepala menengadah ke KIRI
    Nilai positif = Kepala menengadah ke KANAN
    Nilai ~0 = Kepala menghadap depan
    """
    left_eye = face_landmarks[0]
    right_eye = face_landmarks[1]
    nose = face_landmarks[2]
    
    # Titik tengah mata (sumbu X)
    eye_center_x = (left_eye[0] + right_eye[0]) / 2.0
    
    # Lebar mata (untuk normalisasi jarak)
    eye_distance = abs(right_eye[0] - left_eye[0]) + 1e-6
    
    # Offset hidung dari tengah mata (dinormalisasi)
    offset = (nose[0] - eye_center_x) / eye_distance
    
    return offset

# ============================================================
# STATE MACHINE: LIVENESS LOGIC
# ============================================================
def run_liveness():
    cap = cv2.VideoCapture(0)
    
    state = "WAITING_FACE"
    step = 0       # 0: Putar Kanan, 1: Putar Kiri
    step_passed = [False, False]
    challenge_start_time = 0
    last_recognized = "Unknown"
    last_sim = 0.0
    dir_history = []

    print("\n=== LAB 4: LIVENESS DETECTION (HEAD TURN) ===")
    print("Instruksi:")
    print("1. Arahkan wajah menghadap depan ke kamera.")
    print("2. Ketika diminta, PUTAR KEPALA KE KANAN.")
    print("3. Ketika diminta, PUTAR KEPALA KE KIRI.")
    print("4. Kalau foto statis di HP, sistem akan MENOLAK.")
    print("5. Tekan 'q' untuk keluar.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) # Mirror
        faces = app.get(frame)

        # ------------------------------------------------------
        # STATE 1: MENUNGGU WAJAH
        # ------------------------------------------------------
        if state == "WAITING_FACE":
            cv2.putText(frame, "Arahkan wajah ke kamera...", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            if faces and len(faces[0].landmark_2d_106) > 0:
                state = "CHALLENGE_TURN_RIGHT"
                step = 0
                step_passed = [False, False]
                challenge_start_time = time.time()
                dir_history.clear()

        # ------------------------------------------------------
        # STATE 2: TANTANGAN PUTAR KANAN
        # ------------------------------------------------------
        elif state == "CHALLENGE_TURN_RIGHT":
            elapsed = time.time() - challenge_start_time
            remaining = max(0, CHALLENGE_WINDOW - elapsed)

            if faces:
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                
                offset = estimate_head_direction(face.landmark_2d_106)
                dir_history.append(offset)
                if len(dir_history) > 5: dir_history.pop(0)
                smooth_offset = np.mean(dir_history)

                # Gambar UI
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"Langkah 1: PUTAR KEPALA KE KANAN >>>", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Deteksi: {smooth_offset:.2f} (Butuh > {HEAD_TURN_THRESHOLD})", (50, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                if smooth_offset < HEAD_TURN_THRESHOLD:
                    step_passed[0] = True
                    state = "CHALLENGE_TURN_LEFT"
                    dir_history.clear()
            else:
                cv2.putText(frame, "Wajah hilang!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if elapsed > CHALLENGE_WINDOW: state = "REJECTED_SPOOF"

        # ------------------------------------------------------
        # STATE 3: TANTANGAN PUTAR KIRI
        # ------------------------------------------------------
        elif state == "CHALLENGE_TURN_LEFT":
            elapsed = time.time() - challenge_start_time
            remaining = max(0, CHALLENGE_WINDOW - elapsed)

            if faces:
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                
                offset = estimate_head_direction(face.landmark_2d_106)
                dir_history.append(offset)
                if len(dir_history) > 5: dir_history.pop(0)
                smooth_offset = np.mean(dir_history)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"Langkah 2: <<< PUTAR KEPALA KE KIRI", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Deteksi: {smooth_offset:.2f} (Butuh < -{HEAD_TURN_THRESHOLD})", (50, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                if smooth_offset > -HEAD_TURN_THRESHOLD:
                    step_passed[1] = True
                    state = "RECOGNITION"
            else:
                cv2.putText(frame, "Wajah hilang!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if elapsed > CHALLENGE_WINDOW: state = "REJECTED_SPOOF"

        # ------------------------------------------------------
        # STATE 4: RECOGNITION (Liveness Passed!)
        # ------------------------------------------------------
        elif state == "RECOGNITION":
            if faces:
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                query_emb = face.embedding / np.linalg.norm(face.embedding)
                best_name, best_sim = "Unknown", -1.0
                for name, ref_emb in db.items():
                    sim = float(np.dot(query_emb, ref_emb))
                    if sim > best_sim:
                        best_sim, best_name = sim, name
                
                if best_sim >= THRESHOLD_RECOGNITION:
                    last_recognized = best_name
                    last_sim = best_sim
                    state = "RECOGNIZED"
                else:
                    state = "REJECTED_UNKNOWN"

        # ------------------------------------------------------
        # STATE 5: BERHASIL
        # ------------------------------------------------------
        elif state == "RECOGNIZED":
            if faces:
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            cv2.putText(frame, f"LIVE! Welcome, {last_recognized} ({last_sim:.2f})", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, "Liveness Check Passed (Head Turn)", (50, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1)
            time.sleep(3)
            state = "WAITING_FACE"

        # ------------------------------------------------------
        # STATE 6: DITOLAK
        # ------------------------------------------------------
        elif state in ["REJECTED_SPOOF", "REJECTED_UNKNOWN"]:
            if faces:
                face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            if state == "REJECTED_SPOOF":
                cv2.putText(frame, "SPOOF DETECTED! (Tidak ada gerakan kepala)", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "LIVE tapi wajah tidak dikenali", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            time.sleep(2)
            state = "WAITING_FACE"

        # ------------------------------------------------------
        cv2.imshow("Lab 4: Anti-Spoofing Head Turn (Tekan 'q')", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_liveness()