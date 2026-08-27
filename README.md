# Kutup Bölgelerinde Yapay Zekâ Tabanlı Çok Değişkenli Risk Analizi ve Güvenli Rota Planlama Sistemi

Bu proje, **kutup bölgelerinde gerçekleştirilen bilimsel araştırma ve saha faaliyetlerinde karşılaşılabilecek çevresel risklerin yapay zekâ ile analiz edilmesi ve daha güvenli rotaların belirlenmesi** amacıyla geliştirilmiştir.

## Projenin Amacı

Kutup bölgelerinde hava sıcaklığı, rüzgâr, deniz buzu, görüş mesafesi ve diğer çevresel koşullar kısa mesafelerde ve kısa zaman aralıklarında önemli ölçüde değişebilmektedir.

Bu projede farklı çevresel değişkenlerin birlikte değerlendirilerek belirli bir konum veya rota için **risk seviyesinin tahmin edilmesi** ve bu risk değerleri kullanılarak **daha güvenli rotaların oluşturulması** amaçlanmaktadır.

## Sistem Nasıl Çalışır?

Sistem temel olarak şu işlem adımlarından oluşmaktadır:

**Çevresel Veriler → Veri Ön İşleme → Yapay Zekâ Risk Analizi → Risk Haritası → Rota Alternatiflerinin Değerlendirilmesi → Güvenli Rota**

Sistem farklı çevresel değişkenleri aynı anda değerlendirerek her bölge için bir **risk skoru** ve **risk sınıfı** oluşturur.

Daha sonra rota planlama algoritması yalnızca en kısa mesafeyi değil, rota üzerindeki tahmini çevresel riskleri de dikkate alarak daha güvenli bir güzergâh belirlemeye çalışır.

## Kullanılan Veriler

Projede risk değerlendirmesi için çok değişkenli bir veri yapısı kullanılmaktadır. Bunlar arasında:

* Hava sıcaklığı
* Rüzgâr hızı ve yönü
* Deniz ve buz koşulları
* Görüş koşulları
* Atmosferik değişkenler
* Konumsal bilgiler
* Rota özellikleri

gibi çevresel ve coğrafi parametreler bulunmaktadır.

Güncel çevresel verilerin sisteme aktarılabilmesi amacıyla meteorolojik ve denizel veri kaynaklarından yararlanılabilecek bir yapı oluşturulmuştur.

## Yapay Zekâ Tabanlı Risk Analizi

Toplanan çevresel veriler makine öğrenmesi modellerine aktarılmaktadır.

Sistem iki temel tahmin gerçekleştirmektedir:

### Risk Skoru

Belirli bir konumun çevresel koşullarına göre sayısal bir risk değeri hesaplanır.

### Risk Sınıfı

Risk değerleri kullanılarak bölgeler farklı risk seviyelerine ayrılır.

Bu sayede tek bir çevresel değişkene bakmak yerine birçok değişkenin birlikte oluşturduğu risk değerlendirilebilir.

## Güvenli Rota Planlama

Klasik rota planlama sistemlerinde çoğunlukla mesafe veya seyahat süresi önceliklidir.

Bu projede ise rota maliyetine **çevresel risk** de dahil edilmektedir.

Bu nedenle:

**En Kısa Rota ≠ Her Zaman En Güvenli Rota**

Sistem, başlangıç ve hedef noktası arasında farklı güzergâhları değerlendirerek toplam çevresel riski azaltan bir rota oluşturmayı amaçlamaktadır.

## Risk Haritası

Tahmin edilen risk değerleri coğrafi koordinatlarla eşleştirilerek harita üzerinde gösterilebilir.

Böylece kullanıcı:

* Düşük riskli bölgeleri,
* Orta riskli bölgeleri,
* Yüksek riskli bölgeleri,
* Önerilen güvenli rotayı

harita üzerinden inceleyebilir.

## Kullanılan Teknolojiler

* Python
* Makine Öğrenmesi
* Scikit-learn
* Pandas
* NumPy
* Joblib
* Coğrafi veri işleme
* Rota planlama algoritmaları
* Meteorolojik ve denizel veri servisleri

## Projenin Özgün Değeri

Projenin temel yaklaşımı, kutup bölgelerindeki riskleri tek bir çevresel parametre üzerinden değerlendirmek yerine **çok sayıda çevresel ve coğrafi değişkeni birlikte analiz etmektir**.

Yapay zekâ tarafından oluşturulan risk tahminlerinin doğrudan rota planlama aşamasına dahil edilmesiyle yalnızca kısa rota bulmak yerine **risk açısından daha güvenli rota belirlenmesi** hedeflenmektedir.

## Kullanım Alanları

Sistem;

* Kutup araştırma ekipleri,
* Bilimsel saha çalışmaları,
* Araştırma istasyonları arasındaki ulaşım,
* Kara ve deniz operasyonları,
* Lojistik faaliyetleri,
* Çevresel risk analizi

gibi alanlarda karar destek sistemi olarak kullanılabilecek şekilde geliştirilmektedir.

## Proje Kapsamı

Bu çalışma, **TÜBİTAK 2204-C Kutup Araştırmaları Proje Yarışması** kapsamında geliştirilen bir araştırma projesidir.

> **Kutup Bölgelerinde Yapay Zekâ Tabanlı Çok Değişkenli Risk Analizi ve Güvenli Rota Planlama Sistemi**
