Untuk menguji efektivitas Test-Time Adaptation (TTA) dalam tugas medical image captioning, skema
eksperimennya harus dirancang agar:

Memisahkan kontribusi TTA dari komponen lain (seperti retrieval, pretrained model, dll).
Menunjukkan manfaat TTA saat domain berubah (misalnya domain shift antar rumah sakit, alat
pencitraan, atau gaya laporan).
Berikut adalah skema pengujian TTA yang direkomendasikan:
����� 1. Setup Dataset untuk Domain Shift
Agar TTA relevan, kita perlu menguji kemampuan adaptasi model terhadap pergeseran domain:

Skema Train/Test Domain Tujuan

A. In-domain ROCO → ROCO (hold-out test) Uji baseline + TTA (tanpa domain shift)

B. Cross-
domain ROCO → MIMIC-CXR / IU X-Ray Domain shift antar institusi / gaya laporan

C. Style shift ROCO → ROCO-synthetic / ROCO-dialect Simulasi perubahan gaya / terminologi klinis

D. Zero-shot ROCO ray) → Unseen modality (e.g. CT → X- Cek robustnes adaptasi lintas modalitas

 2. Arsitektur dan Komponen yang Diuji
Pastikan ada kontrol eksperimen yang membandingkan konfigurasi berikut:

Model Retrieval TTA Tujuan

A. BLIP2 pretrained   Baseline captioner

B. + Retrieval 脥�  Efek prototipe context

C. + TTA (LoRA/1D)  脥� Efek adaptasi test-time

D. + Retrieval + TTA 脥� 脥� Efek sinergi

Model Retrieval TTA Tujuan

E. + RLCF-style reward TTA 脥� 脥� Bandingkan dengan TTA lain (baseline TTA state-of-the-art)

굂굃굄 3. Evaluasi dan Metrik
Gunakan metrik berikut:
a. Evaluasi Teks
 BLEU-1/2/3/
 METEOR
 ROUGE-L
 CIDEr
 BERTScore
b. Evaluasi Klinis
 CheXpert label match accuracy/F1 (jika X-ray)
 RadGraph F1 (struktur entitas medis)
 Entity-level recall (jumlah istilah medis penting yang muncul)
c. Evaluasi Robustness dan Adaptasi
 Δ performance sebelum dan sesudah TTA
 Plot “performance vs. domain distance”
 Jika memungkinkan, plot convergence loss vs step untuk TTA (menunjukkan learning stabil)

脥깩깪 4. Prosedur Adaptasi TTA
Pada saat inferensi, TTA dijalankan untuk setiap gambar secara online:

Input: gambar uji x
Forward pass: hasilkan caption c awal
Compute loss:
o Jika menggunakan reward-based TTA → gunakan CLIPScore atau similarity capƟon-image
o Jika supervised → gunakan proxy label dari data mirip
Optimasi ringan: update subset parameter (misal LoRA atau 1D vector) selama N iterasi
Inference ulang: hasilkan caption final ĉ setelah TTA
굇굃굈굉굊 5. Studi Ablasi TTA
 Bandingkan jenis TTA:
o LoRA vs. 1D Vector adaptation
o Additive vs. Scaling vector adaptation
o Layer mana yang diadaptasi (Q/K/V atau hanya Q)
 Jumlah langkah adaptasi (N = 5, 10, 20) → cek efek pada akurasi dan runƟme
 Learning rate tuning
 Ablasi dengan dan tanpa freeze encoder utama

醨醩醪醫醬醭醮醯醰醱鞽鞾鞿韀醲醳韁韂韃韄韅韆韇韈醴韉韊韋 6. User Study (Opsional tapi kuat)
 Bandingkan caption pre-TTA dan post-TTA di 20–50 sampel
 Minta radiolog atau expert menilai:
o Kualitas medis (1–5)
o Kejelasan, keakuratan, dan kelengkapan
 Tampilkan hasil dalam bar chart atau heatmap preferensi