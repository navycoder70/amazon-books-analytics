# Kitapeka · Amazon Books Analytics

[Demoyu aç](https://navycoder70.github.io/kitapeka/?lang=tr) · [English](README.md)

Yıl, tür ve yazara göre listeyi filtrele. Kendi dosyanı yüklemek için Streamlit uygulamasını çalıştır. Yorum sayısı satış adedi değildir. Aynı kitap farklı yıllarda yer alsa bile eğitim ve test arasında paylaşılmaz.

## Yerel önizleme

Proje dizininde Python 3 ile `python -m http.server 8080 --directory web` çalıştır. http://localhost:8080 adresini aç. Bu önizleme yalnızca tarayıcı sürümünü sunar.

## Mimari

CSV → pandas validation → DuckDB aggregates → scikit-learn → Streamlit / static JSON

![Mobil](docs/mobile.png)

[Kurulum, testler ve sınırlamalar](README.md)
