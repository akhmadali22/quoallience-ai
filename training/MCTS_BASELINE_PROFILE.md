# MCTS Baseline Profiling

## Tujuan
Mengukur perilaku MCTS saat ini sebelum mengubah mekanisme pencarian. Audit ini
observasional: tidak melatih model, menulis checkpoint, atau mengubah kode MCTS/engine.

## Menjalankan
Dari root repository:

    bash training/run_mcts_baseline_profile.sh

Parameter dapat dioverride, misalnya:

    SIMULATIONS=128 POSITIONS=20 DEVICE=cpu bash training/run_mcts_baseline_profile.sh

Checkpoint default: models/checkpoints/neural_v1.pt

Output:
data/diagnostics/mcts_baseline_profile/run_001/summary.json

## Konfigurasi yang dipertahankan
- 64 simulasi, c_puct=1.5.
- Progressive widening aktif.
- Semua aksi pion legal langsung aktif.
- 8 kandidat tembok awal.
- Widening coefficient 2.0 dan exponent 0.5.
- Root Dirichlet noise nonaktif.
- Seluruh penyesuaian eksperimental lain nonaktif.

## Metrik
- Aksi legal root, aksi aktif, dan tembok yang masih pending.
- Kunjungan aksi pion dibanding tembok.
- Entropy prior jaringan dibanding entropy distribusi kunjungan.
- Aksi root aktif yang tidak pernah dikunjungi.
- Node ekspansi, evaluasi neural, dan pemanggilan seleksi per kedalaman.
- Kedalaman leaf maksimum dan rata-rata.
- Durasi pencarian.
- Jumlah panggilan engine has_path dan blocked.

## Korpus posisi
Posisi dibuat dari random legal playout dengan seed tetap, mulai dari posisi awal
hingga max-ply. Jika kedua kategori legal, aksi pion dipilih 65% dan tembok 35%.
Korpus ini reproducible untuk diagnosis, tetapi bukan distribusi posisi kompetitif.

Cache BFS dibersihkan sebelum setiap search. Satu warm-up search dikecualikan dari
pengukuran untuk mengurangi overhead pemakaian pertama PyTorch.

## Batas interpretasi
1. Metrik waktu dan bentuk pohon bukan ukuran playing strength.
2. Prior tembok tinggi dengan kunjungan rendah tidak otomatis merupakan bug.
3. Banyak pending wall menunjukkan progressive widening membatasi frontier tembok.
4. Bandingkan prior entropy dan visit entropy untuk melihat bagaimana search
   membentuk ulang distribusi aksi dari jaringan.
5. Kedalaman adalah kedalaman pohon relatif terhadap root, bukan nomor ply permainan.
6. Profil engine mengukur panggilan blocked/has_path, bukan dekomposisi lengkap waktu.
7. Ulangi benchmark jika variasi waktu besar; jangan tuning dari satu run.

## Gerbang keputusan
Setelah JSON diperiksa, pilih satu bottleneck dominan:
- cakupan aksi root / progressive widening;
- alokasi kunjungan PUCT;
- kedalaman dangkal / biaya ekspansi;
- biaya validasi langkah dan pemeriksaan jalur engine;
- throughput inferensi neural.

Baru setelah itu rancang satu eksperimen terisolasi. Jangan mengubah PUCT,
widening, network, dan engine secara bersamaan.
