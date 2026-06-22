# Kutup Bölgelerinde Yapay Zekâ Tabanlı Çok Değişkenli Risk Analizi ve Güvenli Rota Planlama Sistemi

Bu paket Render'a yüklenmeye hazırdır.

## Yerel çalıştırma
```cmd
pip install -r requirements.txt
python app.py
```

## Render ayarları
Build Command:
```bash
pip install -r requirements.txt
```

Start Command:
```bash
gunicorn app:server --workers 1 --threads 4 --timeout 180
```

## Environment Variables
Render panelinden şunları ekle:

- `COPERNICUSMARINE_SERVICE_USERNAME` = Copernicus Marine e-posta/kullanıcı adı
- `COPERNICUSMARINE_SERVICE_PASSWORD` = Copernicus Marine şifresi

AIS kullanacaksan daha sonra AIS anahtarı için de ayrıca alan eklenebilir.

## Ana dosyalar
- `app.py`: Render'ın çalıştıracağı ana Dash uygulaması
- `risk_score_model.joblib`: AI risk skoru modeli
- `risk_class_model.joblib`: AI risk sınıfı modeli
- `arctic_advanced_dataset.csv`: grid/veri tabanı
- `polar_large_dataset.csv`: ek kutup veri seti
