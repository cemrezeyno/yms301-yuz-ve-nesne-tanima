"""Uygulamanın giriş noktası.

Çalıştırma (proje kök dizininde):
    streamlit run main.py

Bu dosya yalnızca web arayüzünü başlatır; iş mantığı src/ altındadır.
"""

from src.web.app import main

main()
