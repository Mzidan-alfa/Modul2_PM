# ==========================================
# LAB 2 - Frontend: Tkinter GUI
# Jalankan: python lab2_gui.py
# ==========================================

import tkinter as tk
from tkinter import filedialog, messagebox
import requests
import io
from PIL import Image, ImageTk

API_URL = "http://localhost:8000/detect_image"

class DetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Lab 2: Object Detection GUI")
        self.root.geometry("800x650")
        self.root.configure(bg="#2b2b2b")

        # Header
        tk.Label(root, text="🔍 Faster R-CNN: Person & Bicycle", font=("Helvetica", 16, "bold"),
                 bg="#2b2b2b", fg="white").pack(pady=10)

        # Frame Canvas
        self.image_frame = tk.Frame(root, bg="#404040", bd=2, relief="sunken")
        self.image_frame.pack(padx=20, pady=5, fill="both", expand=True)

        self.canvas = tk.Canvas(self.image_frame, bg="#404040", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.placeholder = tk.Label(self.canvas, text="📷 Klik 'Pilih Gambar' untuk memulai", 
                                    font=("Helvetica", 14), bg="#404040", fg="#888888")
        self.canvas.create_window(400, 280, window=self.placeholder)

        # Frame Tombol
        ctrl_frame = tk.Frame(root, bg="#2b2b2b")
        ctrl_frame.pack(fill="x", padx=20, pady=10)

        btn_style = {"font": ("Helvetica", 12, "bold"), "bd": 0, "padx": 20, "pady": 8, "cursor": "hand2"}

        self.btn_open = tk.Button(ctrl_frame, text="📁 Pilih Gambar", bg="#4CAF50", fg="white",
                                  command=self.open_file, **btn_style)
        self.btn_open.pack(side="left", padx=5)

        self.btn_detect = tk.Button(ctrl_frame, text="🚀 Deteksi", bg="#2196F3", fg="white",
                                    command=self.detect, state="disabled", **btn_style)
        self.btn_detect.pack(side="left", padx=5)

        # Status Bar
        self.status_var = tk.StringVar(value="Siap.")
        tk.Label(root, textvariable=self.status_var, bg="#1a1a1a", fg="#aaaaaa",
                 font=("Helvetica", 10), anchor="w", padx=10, pady=5).pack(fill="x", side="bottom")

        self.current_image_path = None

    def open_file(self):
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar", filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.current_image_path = file_path
            self.current_image_pil = Image.open(file_path)
            self.display_image(self.current_image_pil)
            self.btn_detect.config(state="normal")
            self.status_var.set(f"Gambar dimuat: {file_path.split('/')[-1]}")

    def display_image(self, pil_img):
        self.canvas.delete("all")
        canvas_w = self.canvas.winfo_width() or 750
        canvas_h = self.canvas.winfo_height() or 500
        pil_img.thumbnail((canvas_w - 20, canvas_h - 20), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(pil_img)
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=self.tk_image)

    def detect(self):
        if not self.current_image_path:
            return

        self.btn_detect.config(state="disabled")
        self.status_var.set("⏳ Menghubungi server API...")

        try:
            with open(self.current_image_path, "rb") as f:
                files = {"file": (self.current_image_path, f, "image/jpeg")}
                response = requests.post(API_URL, files=files, timeout=30)

            if response.status_code == 200:
                result_img = Image.open(io.BytesIO(response.content))
                self.display_image(result_img)
                self.status_var.set("✅ Deteksi selesai! (Hijau=Person, Merah=Bicycle)")
            else:
                self.status_var.set(f"❌ Error Server: {response.status_code}")
        except requests.exceptions.ConnectionError:
            messagebox.showerror("Error", "Tidak bisa terhubung ke server!\n\nPastikan Anda menjalankan 'uvicorn lab2_backend:app --reload' di terminal lain.")
            self.status_var.set("❌ Gagal konek ke server.")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status_var.set("❌ Terjadi kesalahan")

        self.btn_detect.config(state="normal")

if __name__ == "__main__":
    root = tk.Tk()
    app = DetectionGUI(root)
    root.mainloop()