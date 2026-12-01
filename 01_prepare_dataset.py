import pandas as pd
import numpy as np
import glob
import os
import re
from datetime import timedelta

# ==========================================
# KONFIGURACJA ŚCIEŻEK
# ==========================================
DATA_DIR = 'data'
ABP_FILE = os.path.join(DATA_DIR, 'ABP.csv')
DIARY_FILE = os.path.join(DATA_DIR, 'Dzienniczki ABP.csv')
OUTPUT_FILE = os.path.join(DATA_DIR, 'master_dataset.parquet')

# Opcje wyświetlania błędów Pandas (wyciszamy ostrzeżenia o kopii na rzecz czystego kodu)
pd.options.mode.chained_assignment = None 

# ==========================================
# FUNKCJE PRZETWARZAJĄCE (PIPELINE)
# ==========================================

def load_and_fix_ecg(file_f, file_t, date_str):
    """Wczytuje pliki EKG, łączy je i naprawia problem przejścia przez północ."""
    df_f = pd.read_csv(file_f, sep=';', decimal=',')
    df_t = pd.read_csv(file_t, sep=';', decimal=',')
    
    df = pd.merge(df_t, df_f[['Czas', 'HF', 'LF']], on='Czas')
    df['Czas_dt'] = pd.to_datetime(date_str + ' ' + df['Czas'], format='%Y%m%d %H:%M:%S', errors='coerce')
    df = df.dropna(subset=['Czas_dt']).reset_index(drop=True)
    
    # Obsługa północy
    midnight_indices = df[df['Czas_dt'].diff() < timedelta(0)].index
    if not midnight_indices.empty:
        split_idx = midnight_indices[0]
        df.loc[split_idx:, 'Czas_dt'] += timedelta(days=1)
        
    return df

def synchronize_and_merge(df_ecg, df_abp):
    """Szuka przesunięcia czasu (korelacja Pearsona) i łączy tabele (merge_asof)."""
    df_abp_clean = df_abp[df_abp['HR'] > 0].copy()
    if df_abp_clean.empty:
        raise ValueError("Brak prawidłowych odczytów HR w danych ABP.")

    df_ecg_ts = df_ecg.set_index('Czas_dt').sort_index()
    df_abp_ts = df_abp_clean.set_index('ReadingTime').sort_index()

    hr_ecg = df_ecg_ts['średnia [bpm]'].resample('5min').mean()
    hr_abp = df_abp_ts['HR'].resample('5min').mean().interpolate(method='linear')

    common_start = max(hr_ecg.index.min(), hr_abp.index.min()) - pd.Timedelta(hours=3)
    common_end = min(hr_ecg.index.max(), hr_abp.index.max()) + pd.Timedelta(hours=3)

    hr_ecg_window = hr_ecg[(hr_ecg.index >= common_start) & (hr_ecg.index <= common_end)]
    hr_abp_window = hr_abp[(hr_abp.index >= common_start) & (hr_abp.index <= common_end)]

    best_shift = 0
    best_corr = -1
    max_shift_intervals = 36 

    for shift in range(-max_shift_intervals, max_shift_intervals + 1):
        shifted_abp = hr_abp_window.shift(shift)
        corr = hr_ecg_window.corr(shifted_abp)
        if pd.notna(corr) and corr > best_corr:
            best_corr = corr
            best_shift = shift
    
    # ZABEZPIECZENIE: Jeśli najlepsza znaleziona korelacja jest tragiczna (np. < 0.3)
    # lub została na domyślnym -1, to znaczy, że urządzenia mierzyły "w kosmos".
    if best_corr < 0.3:
        raise ValueError(f"Odrzucono: Brak synchronizacji czujników (Max korelacja: {best_corr:.2f})")

    offset_minutes = best_shift * 5
    df_abp_clean['CorrectedTime'] = df_abp_clean['ReadingTime'] + pd.Timedelta(minutes=offset_minutes)

    df_ecg_sorted = df_ecg.sort_values('Czas_dt')
    df_abp_sorted = df_abp_clean.sort_values('CorrectedTime')

    # FIX: Wymuszenie identycznej rozdzielczości czasu dla restrykcyjnego merge_asof
    df_ecg_sorted['Czas_dt'] = df_ecg_sorted['Czas_dt'].astype('datetime64[ns]')
    df_abp_sorted['CorrectedTime'] = df_abp_sorted['CorrectedTime'].astype('datetime64[ns]')

    df_merged = pd.merge_asof(
        df_ecg_sorted,
        df_abp_sorted,
        left_on='Czas_dt',
        right_on='CorrectedTime',
        direction='nearest',
        tolerance=pd.Timedelta(minutes=15)
    )
    return df_merged, offset_minutes, best_corr

def apply_mad_filter(df_merged):
    """Zaznacza anomalie (outliery) używając statystyki MAD."""
    df_merged['HR_diff'] = (df_merged['średnia [bpm]'] - df_merged['HR']).abs()
    df_diff_clean = df_merged.dropna(subset=['HR_diff'])
    
    if df_diff_clean.empty:
        df_merged['Is_Outlier'] = False
        return df_merged

    median_diff = df_diff_clean['HR_diff'].median()
    mad = (df_diff_clean['HR_diff'] - median_diff).abs().median()
    mad = 1.0 if mad == 0 else mad 
    prog_mad = median_diff + (3 * mad)

    df_merged['Is_Outlier'] = df_merged['HR_diff'] > prog_mad
    return df_merged

def apply_diary_labels(df_merged, mrn, df_diary):
    """Dodaje etykiety Faza_Dziennik na podstawie pliku z dzienniczkami."""
    rekord = df_diary[df_diary['MRN'] == mrn]
    
    if rekord.empty or pd.isna(rekord['Start_1'].values[0]):
        df_merged['Faza_Dziennik'] = 'Brak Danych'
        return df_merged

    try:
        czas_start = pd.to_datetime(rekord['Start_1'].values[0], format='%H:%M').time()
        czas_koniec = pd.to_datetime(rekord['Koniec_1'].values[0], format='%H:%M').time()
    except Exception:
        df_merged['Faza_Dziennik'] = 'Błąd Formatu'
        return df_merged

    def oznacz_faze(dt):
        t_curr = dt.time()
        if czas_start > czas_koniec: 
            return 'Sen' if (t_curr >= czas_start or t_curr <= czas_koniec) else 'Aktywność'
        else:
            return 'Sen' if (t_curr >= czas_start and t_curr <= czas_koniec) else 'Aktywność'

    df_merged['Faza_Dziennik'] = df_merged['Czas_dt'].apply(oznacz_faze)
    return df_merged

def engineer_features(df_merged):
    """Generuje okna kroczące i cechy dla modelu LSTM."""
    df_features = df_merged.set_index('Czas_dt').sort_index().copy()

    df_features['EKG_Mean_15m'] = df_features['średnia [bpm]'].rolling('15min').mean()
    df_features['EKG_Mean_30m'] = df_features['średnia [bpm]'].rolling('30min').mean()
    df_features['EKG_Std_30m']  = df_features['średnia [bpm]'].rolling('30min').std()
    
    df_features['EKG_Delta_5m'] = df_features['średnia [bpm]'].diff()
    df_features['Sys_Delta_5m'] = df_features['Systolic'].diff()
    
    df_features['LF_HF_Ratio'] = df_features['LF'] / df_features['HF'].replace(0, 1)

    return df_features.reset_index()

# ==========================================
# GŁÓWNA PĘTLA PRZETWARZANIA
# ==========================================

if __name__ == "__main__":
    print("Rozpoczynam przygotowanie zbioru danych...")

    # Wczytanie globalnych baz (Ciśnienie i Dzienniczki)
    print("Wczytywanie bazy ABP i Dzienniczków...")
    df_abp_all = pd.read_csv(ABP_FILE, sep=';')
    df_abp_all['ReadingTime'] = pd.to_datetime(df_abp_all['ReadingTime'])

    df_diary_all = pd.read_csv(DIARY_FILE, sep=';', skiprows=1, 
                               names=['MRN', 'Start_1', 'Koniec_1', 'Start_2', 'Koniec_2'],
                               encoding='cp1250')

    # Pobranie listy wszystkich plików Holtera T (sufiks _t.csv)
    t_files = glob.glob(os.path.join(DATA_DIR, '*_HRV_t.csv'))
    
    all_patients_data = []
    sukces = 0
    bledy = 0

    print(f"Znaleziono {len(t_files)} plików EKG pacjentów do przetworzenia. Startujemy!\n")

    for file_t in t_files:
        basename = os.path.basename(file_t)
        parts = basename.split('_')
        mrn = f"{parts[0]}_{parts[1]}"
        date_str = parts[2]
        
        file_f = file_t.replace('_t.csv', '_f.csv')
        
        if not os.path.exists(file_f):
            print(f"[POMINIĘTO] {mrn}: Brak pliku _f.csv")
            bledy += 1
            continue

        print(f"Przetwarzanie pacjenta: {mrn}...", end=" ")

        try:
            # 1. EKG
            df_ecg = load_and_fix_ecg(file_f, file_t, date_str)
            
            # 2. Ciśnienie (filtrujemy tylko dla obecnego pacjenta)
            df_abp_patient = df_abp_all[df_abp_all['MRN'] == mrn].copy()
            if df_abp_patient.empty:
                raise ValueError("Brak odczytów w głównym pliku ABP.csv")

            # 3. Synchronizacja
            df_merged, offset, corr = synchronize_and_merge(df_ecg, df_abp_patient)
            
            # 4. Detekcja Anomalii (MAD)
            df_merged = apply_mad_filter(df_merged)
            
            # 5. Etykiety z Dzienniczka
            df_merged = apply_diary_labels(df_merged, mrn, df_diary_all)
            
            # 6. Feature Engineering
            df_final = engineer_features(df_merged)
            
            # Dodajemy kolumnę MRN, żeby po złączeniu wszystkich wiedzieć czyje to dane!
            df_final['MRN'] = mrn
            
            all_patients_data.append(df_final)
            print(f"OK (Korelacja: {corr:.2f}, Offset: {offset}m)")
            sukces += 1
            
        except Exception as e:
            print(f"BŁĄD: {str(e)}")
            bledy += 1

    # ==========================================
    # ZAPIS WYNIKÓW
    # ==========================================
    print(f"\nPodsumowanie: Przetworzono poprawnie {sukces} pacjentów. Błędy: {bledy}.")
    
    if all_patients_data:
        print("Łączenie danych w jeden Master Dataset...")
        master_df = pd.concat(all_patients_data, ignore_index=True)
        
        # Zapisujemy do Parquet (znacznie wydajniejszy dla ML niż CSV)
        master_df.to_parquet(OUTPUT_FILE, index=False)
        print(f"ZAKOŃCZONO! Zapisano plik: {OUTPUT_FILE} (Liczba wierszy: {len(master_df)})")
    else:
        print("Nie udało się przetworzyć żadnego pacjenta. Brak pliku wyjściowego.")
