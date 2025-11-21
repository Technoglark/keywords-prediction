import librosa
import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
from tqdm.notebook import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

TARGET_SAMPLES = 22050


def calculate_mfcc_features(file: str, out=None|pd.DataFrame, usr=22050, mean=True):
    signal, sr = librosa.load(file, sr=usr)

    if len(signal) > TARGET_SAMPLES:
        signal = signal[: TARGET_SAMPLES]

    mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=40, hop_length=512)
    cent = librosa.feature.spectral_centroid(y=signal, sr=usr)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)
    zrate=librosa.feature.zero_crossing_rate(signal)

    if mean:
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        cent_mean = np.mean(cent)
        cent_std = np.std(cent)
        rolloff_mean = np.mean(rolloff)
        rolloff_std = np.std(rolloff)
        zrate_mean = np.mean(zrate)
        zrate_std = np.std(zrate)
        features = np.hstack((mfccs_mean, mfccs_std, cent_mean, cent_std, rolloff_mean, rolloff_std, zrate_mean, zrate_std))
    else:
        mfccs = mfccs.ravel().reshape(1, -1)
        features = np.hstack((mfccs, cent, rolloff, zrate))
    return features


def process_file(file_path, folder_name, mean):
    try:
        target_name = np.array([[folder_name]])
        object_features = calculate_mfcc_features(file=file_path, mean=mean)
        object_features = np.hstack((object_features, target_name))
        return pd.DataFrame(object_features)
    except Exception as e:
        print(f'error while processing file: {file_path}: {e}')
        return None



def parse_folders(path_to_folders, mean=True, n_workers=None):
    all_dataframes = []
    folders = [f for f in os.listdir(path_to_folders) if os.path.isdir(os.path.join(path_to_folders, f))]

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for folder in folders:
            folder_path = os.path.join(path_to_folders, folder)
            for file_name in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file_name)
                futures.append(executor.submit(process_file, file_path, folder, mean))

        # Используем tqdm для отслеживания прогресса выполнения задач
        for future in tqdm(as_completed(futures), total=len(futures), desc="Обработка файлов"):
            result = future.result()
            if result is not None:
                all_dataframes.append(result)

    if not all_dataframes:
        return pd.DataFrame()

    return pd.concat(all_dataframes, ignore_index=True)

  