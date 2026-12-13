# ARKAVIDIA 11 - Task 1: status penanganan pengiriman

## Soal (ringkas dari konteks tugas)
- Klasifikasi 7 kelas `status_penanganan`: normal, konfirmasi_alamat, tertunda_operasional, gagal_antar_awal, retur_pengirim, rusak_perjalanan, klaim_hilang.
- Metrik: Macro F1. Kelas penting (rusak, hilang) paling jarang.
- Data: 1.605.862 pengiriman di 9 tabel CSV. Train 1.243.617 baris, test 362.245 baris.
- Aturan: prediksi harus dari model; LLM/AutoML/AI generatif tidak boleh membuat prediksi; wajib notebook yang bisa inferensi tanpa melatih ulang + berkas model.

## Struktur data
Kunci join: `shipment_id` (scan_events, route_segments, invoices), `customer_id`, `courier_id`, `hub_id`, `package_id`, `promo_id`.
Tabel anak (train / test): scan_events 6,8 jt / 2,0 jt baris; route_segments 2,2 jt / 0,64 jt; invoices 1,47 jt / 0,43 jt.

## Metode (`scripts\arkavidia11\task1_baseline.py`, v2)
1. Gabung customers, couriers, hubs, service_packages, promotions ke shipments.
2. Rangkum scan_events, route_segments, invoices per `shipment_id`: jumlah, mean/sum/max/min/std, nilai terakhir, hitungan tiap kategori, jumlah ID unik. Agregasi per blok shipment (RAM stabil).
3. Fitur turunan: frekuensi ID, berat/volume, jarak rute vs jarak, jam rute vs estimasi hari.
4. Target encoding out-of-fold (5-fold, smoothing 20) untuk hub, kurir, pelanggan, paket, promo, kota asal/tujuan, rute kota, hub x paket, region tujuan, channel x pickup. Rasio tiap kelas dihitung tanpa memakai label baris itu sendiri.
5. LightGBM multikelas, bobot kelas sqrt-balanced, holdout 20% stratified, early stopping.
6. Pengali probabilitas per kelas disetel (coordinate search) untuk memaksimalkan Macro F1.
7. Keluaran: model `.txt` LightGBM, `run_info.json`, feature importance, `submission.csv` (urutan sesuai sample).

## Hasil (holdout 10.000 baris dari sampel 50.000 pengiriman)
| Versi | Fitur | Iterasi | Macro F1 argmax | Macro F1 dengan bobot kelas |
|---|---|---|---|---|
| v1 | 210 | 67 | 0,4721 | 0,4785 |
| v2 | 298 | 186 | 0,4996 | **0,5073** |

F1 per kelas v2: normal 0,757; konfirmasi_alamat 0,622; tertunda_operasional 0,620; gagal_antar_awal 0,367; retur_pengirim 0,360; rusak_perjalanan 0,372; klaim_hilang 0,454.
Fitur teratas v2: cust_address_quality, cust_complaint_index, hub_id, cour_courier_score, declared_value, te_courier_id_*, te_hub_id_*.

## Temuan dan perbaikan
- v1 overfit cepat (berhenti iterasi 67). v2: target encoding OOF, lr 0,03, 63 leaves, min 200 data per leaf, L1/L2 lebih kuat, patience 200.
- PerformanceWarning (DataFrame terfragmentasi): kolom baru sekarang digabung sekali dengan `pd.concat`.
- Beban CPU: opsi `--threads`, `--max-bin 127`, `--block-shipments`, `--chunk-rows`, `--pause`; prioritas proses BelowNormal dari PowerShell. Fitur hasil blok identik dengan tanpa blok (diuji).

## Berikutnya
1. Mode full (1,24 jt baris) dengan 6 thread; catat skor holdout, waktu, dan RAM.
2. Kelas lemah: fitur urutan event scan dan rute, ansambel beberapa seed.
3. Notebook inferensi yang memuat model tanpa melatih ulang (syarat panitia), lalu validasi submission dengan `src.prediction_submission validate-file`.
4. Task 2-4: struktur folder `data\real\arkavidia11\task2` dst; konteks soal belum diterima.