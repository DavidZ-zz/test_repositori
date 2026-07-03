import cv2

# Memuat model AI bawaan OpenCV untuk mendeteksi wajah (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Membuka akses kamera (Angka 0 biasanya untuk kamera bawaan laptop)
cap = cv2.VideoCapture(0)

print("Kamera sedang menyala... Tekan 'q' di keyboard untuk keluar.")

while True:
    # Membaca setiap frame/gambar dari kamera
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengambil gambar dari kamera.")
        break

    # Mengubah frame menjadi hitam putih (Grayscale) agar wajah lebih mudah dideteksi
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Mencari wajah di dalam frame kamera
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Proses setiap wajah yang ditemukan
    for (x, y, w, h) in faces:
        # Menentukan area wajah saja (Region of Interest / ROI)
        face_roi = frame[y:y+h, x:x+w]
        
        # Memberikan efek blur yang kuat pada area wajah
        # Angka (99, 99) adalah intensitas blur (harus angka ganjil). Semakin besar, semakin blur.
        blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 30)
        
        # Menempelkan kembali wajah yang sudah diblur ke frame utama
        frame[y:y+h, x:x+w] = blurred_face

    # Membalikkan gambar agar seperti cermin (opsional tapi lebih nyaman dilihat)
    frame_flipped = cv2.flip(frame, 1)

    # Menampilkan hasil akhirnya ke jendela aplikasi
    cv2.imshow('Tren Wajah Blur AI', frame_flipped)

    # Program akan berhenti jika kamu menekan tombol 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Bersihkan dan tutup sistem kamera setelah selesai
cap.release()
cv2.destroyAllWindows()