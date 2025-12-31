# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 14:06:32 2025

@author: sjrin
"""

import os
import librosa
import numpy as np
from pydub import AudioSegment
import pandas as pd

#--------------------------------------
# Convert any file to WAV
#--------------------------------------

def convert_to_wav(input_file):
    file_ext = os.path.splitext(input_file)[1].lower()
    wav_file = input_file.replace(file_ext, ".wav")
    
    if file_ext == ".wav":
        print("File is already WAV.")
        return input_file
    
    print (f"Converting {input_file} to WAV...")
    
    try:
        audio= AudioSegment.from_file(input_file)
        audio.export(wav_file, format="wav")
        print("Converstion successful:", wav_file)
        return wav_file
    except Exception as e:
        print("Error converting file:", e)
        return None
    
#-----------------------------------------
#Analyze audio features
#-----------------------------------------

def analyze_audio(file_path):
    # Load audio
    y, sr = librosa.load(file_path, sr=None)

    # Core spectral features
    rms = librosa.feature.rms(y=y)[0]
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]

    # Tempo
    tempo = librosa.beat.tempo(y=y, sr=sr)[0]

    # Compute core values
    loudness = float(np.mean(rms))
    centroid = float(np.mean(spectral_centroid))
    rolloff_mean = float(np.mean(rolloff))
    flatness_mean = float(np.mean(spectral_flatness))

    # -------------------------------
    # Acousticness proxy (already had this)
    # -------------------------------
    acousticness_proxy = 1.0 - flatness_mean
    acousticness_proxy = float(np.clip(acousticness_proxy, 0.0, 1.0))

    # -------------------------------
    # Energy proxy (same as before)
    # -------------------------------
    energy_proxy = loudness

    # -------------------------------
    # VALENCE PROXY (NEW)
    # -------------------------------
    # Normalize components
    centroid_norm = np.clip((centroid - 1000) / 3000, 0.0, 1.0)
    energy_norm = np.clip(energy_proxy * 15, 0.0, 1.0)  # heuristic scaling
    flatness_norm = 1.0 - float(np.clip(flatness_mean * 5, 0.0, 1.0))

    # Weighted emotional valence estimate
    valence_proxy = (
        0.45 * centroid_norm +   # brighter = happier
        0.35 * energy_norm +     # more energetic = happier
        0.20 * flatness_norm     # smoother (less noisy) = happier
    )
    valence_proxy = float(np.clip(valence_proxy, 0.0, 1.0))

    # -------------------------------
    # Time signature (still assuming 4/4)
    # -------------------------------
    time_signature = 4

    # -------------------------------
    # Suggestion engine (same as before)
    # -------------------------------
    suggestions = []

    if loudness < 0.02:
        suggestions.append("Overall mix is quiet — consider increasing gain or compression.")
    if loudness > 0.1:
        suggestions.append("Mix is loud — check for overcompression or clipping.")

    if centroid < 2000:
        suggestions.append("Mix sounds dark — consider boosting 6–10 kHz.")
    if centroid > 4000:
        suggestions.append("Mix is very bright — reduce harshness around 3–8 kHz.")

    if rolloff_mean < 3000:
        suggestions.append("High frequencies are weak — increase clarity and air.")
    if rolloff_mean > 8000:
        suggestions.append("High end dominates — reduce sibilance and cymbal harshness.")

    return {
        "Loudness (RMS)": loudness,
        # "Brightness (Spectral Centroid)" removed
        # "High-End Rolloff" removed
        "Tempo (BPM)": float(tempo),
        "Energy (RMS-based)": energy_proxy,
        "Acousticness (Proxy)": acousticness_proxy,
        "Valence (Proxy)": valence_proxy,        # <--- NEW
        "Time Signature (Assumed)": time_signature,
        "Suggestions": suggestions,
    }


#---------------------------------------
# Load Spotify Dataset
# --------------------------------------

def load_spotify_dataset(csv_path):
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print ("Could not load dataset:", e)
        return None
    
#--------------------------------------
#
#--------------------------------------
def find_best_reference_match(df, user, genre=None):
    """
    Find the closest reference track using normalized multi-feature matching.
    Uses any of these features when available in BOTH:
      - loudness
      - energy
      - tempo
      - acousticness
      - time_signature
      - valence
    """

    # 1) Optional: filter by genre
    if genre:
        genre_norm = str(genre).lower()
        if "track_genre" in df.columns:
            mask = df["track_genre"].astype(str).str.lower() == genre_norm
            df_genre = df[mask]
            if df_genre.empty:
                print(f"No tracks found for genre '{genre}'. Falling back to all tracks.")
                df_genre = df
        else:
            print("Column 'track_genre' not found. Ignoring genre filter.")
            df_genre = df
    else:
        df_genre = df

    # 2) Build list of usable features
    feature_cols = []
    user_vals = []

    # ---- Loudness ----
    if "loudness" in df_genre.columns and "Loudness (RMS)" in user:
        user_rms = float(user["Loudness (RMS)"])
        user_loudness_db = 20 * np.log10(user_rms + 1e-12)
        feature_cols.append("loudness")
        user_vals.append(user_loudness_db)

    # ---- Energy ----
    if "energy" in df_genre.columns and "Energy (RMS-based)" in user:
        feature_cols.append("energy")
        user_vals.append(float(user["Energy (RMS-based)"]))

    # ---- Tempo ----
    if "tempo" in df_genre.columns and "Tempo (BPM)" in user:
        feature_cols.append("tempo")
        user_vals.append(float(user["Tempo (BPM)"]))

    # ---- Acousticness ----
    if "acousticness" in df_genre.columns and "Acousticness (Proxy)" in user:
        feature_cols.append("acousticness")
        user_vals.append(float(user["Acousticness (Proxy)"]))

    # ---- Time Signature ----
    if "time_signature" in df_genre.columns:
        user_time_sig = float(user.get("Time Signature (Assumed)", 4))
        feature_cols.append("time_signature")
        user_vals.append(user_time_sig)

    # ---- Valence (replaces brightness) ----
    if "valence" in df_genre.columns:
        if "ref_valence" not in feature_cols:  # safety check
            feature_cols.append("valence")
            user_vals.append(np.nan)  # user valence unavailable (but norm still works)

    if not feature_cols:
        raise ValueError("No overlapping features between user mix and dataset to match on.")

    # 3) Build feature matrix
    X = df_genre[feature_cols].astype(float)

    # 4) Min–max normalization
    col_min = X.min()
    col_max = X.max()
    denom = (col_max - col_min).replace(0, 1.0)
    X_norm = (X - col_min) / denom

    # 5) Normalize user feature vector
    user_vec_raw = np.array(user_vals, dtype=float)
    # Replace NaN valence with dataset mean so it doesn't distort matching
    user_vec_raw = np.nan_to_num(user_vec_raw, nan=X_norm.mean().mean())
    user_vec_norm = (user_vec_raw - col_min.values) / denom.values

    # 6) Euclidean distance
    diff = X_norm.values - user_vec_norm
    distances = np.sqrt((diff ** 2).sum(axis=1))

    # 7) Closest track
    best_idx = distances.argmin()
    ref_row = df_genre.iloc[best_idx]

    # 8) Friendly print
    track_title = ref_row.get("track_name", ref_row.get("name", "Unknown Track"))
    artist_name = ref_row.get("artists", ref_row.get("artist_name", "Unknown Artist"))

    print(f"\nClosest reference track (multi-feature normalized match): {track_title} by {artist_name}")
    if genre:
        print(f"Matched within genre: {genre}")

    # 9) Return matching reference features
    return {
        "ref_loudness": ref_row["loudness"],
        "ref_tempo": ref_row["tempo"],
        "ref_key": ref_row.get("key", np.nan),
        "ref_energy": ref_row.get("energy", np.nan),
        "ref_valence": ref_row.get("valence", np.nan),
        "ref_time_signature": ref_row.get("time_signature", np.nan),
        "ref_acousticness": ref_row.get("acousticness", np.nan),
    }



    
#---------------------------------------
# Select a reference track (genre-based)
#---------------------------------------

def get_reference_track_features(df, genre=None):
    if genre:
        df_genre = df[df["track_genre"] == genre]
        if len(df_genre) == 0:
            print(f"No track found for genre '{genre}'. Using random track.")
            ref = df.sample(1).iloc[0]
        else:
            ref = df_genre.sample(1).iloc[0]
    else:
        ref = df.sample(1).iloc[0]
        
    # Be flexible about column names for title/artist printing
    track_title = ref.get("track_name", ref.get("name", "Unknown Track"))
    artist_name = ref.get("artists", ref.get("artist_name", "Unknown Artist"))
    print(f"\nUsing reference track: {track_title} by {artist_name}")
    print(f"\nGenre: {genre}")
    
        
    return {
        "ref_loudness": ref["loudness"],
        "ref_tempo": ref["tempo"],
        "ref_key": ref["key"],
        "ref_energy": ref["energy"],
        "ref_valence": ref["valence"],
        "ref_time_signature": ref["time_signature"]
    }
    


# -----------------------------------
# Compare Mix to Reference Track
# -----------------------------------
def compare_to_reference(user, ref):
    suggestions = []

    # -----------------------------------
    # Loudness comparison (convert RMS -> dB)
    # -----------------------------------
    user_rms = user.get("Loudness (RMS)")
    ref_loudness_db = ref.get("ref_loudness")

    if user_rms is not None and ref_loudness_db is not None and not np.isnan(ref_loudness_db):
        user_loudness_db = 20 * np.log10(float(user_rms) + 1e-12)
        diff_db = user_loudness_db - ref_loudness_db

        if diff_db < -3:
            suggestions.append(
                "Your mix is noticeably quieter (≈ more than 3 dB) than the reference. "
                "You may want to increase overall level or apply more compression/limiting."
            )
        elif diff_db > 3:
            suggestions.append(
                "Your mix is noticeably louder (≈ more than 3 dB) than the reference. "
                "Check for overcompression or clipping and make sure it still feels dynamic."
            )

    # -----------------------------------
    # Energy comparison
    # -----------------------------------
    user_energy = user.get("Energy (RMS-based)")
    ref_energy = ref.get("ref_energy")

    if user_energy is not None and ref_energy is not None and not np.isnan(ref_energy):
        # Roughly map RMS to 0–1 range (heuristic)
        user_energy_norm = np.clip(float(user_energy) / 0.2, 0.0, 1.0)

        if user_energy_norm + 0.15 < ref_energy:
            suggestions.append(
                "Your mix feels less energetic than similar tracks in this genre. "
                "Consider enhancing transients (transient shapers), adding punch to drums, "
                "or tightening low-end."
            )
        elif user_energy_norm - 0.15 > ref_energy:
            suggestions.append(
                "Your mix feels more aggressive/energetic than the reference. "
                "If that isn’t intentional, you could ease off compression or saturation."
            )

    # -----------------------------------
    # Tempo comparison
    # -----------------------------------
    user_tempo = user.get("Tempo (BPM)")
    ref_tempo = ref.get("ref_tempo")

    if user_tempo is not None and ref_tempo is not None and not np.isnan(ref_tempo):
        user_tempo = float(user_tempo)
        ref_tempo = float(ref_tempo)
        tempo_diff = user_tempo - ref_tempo

        # Only comment if they're not very close
        if abs(tempo_diff) > 5:
            if tempo_diff > 0:
                suggestions.append(
                    f"Your track is faster ({user_tempo:.1f} BPM) than the reference "
                    f"({ref_tempo:.1f} BPM). This can change the perceived groove/energy."
                )
            else:
                suggestions.append(
                    f"Your track is slower ({user_tempo:.1f} BPM) than the reference "
                    f"({ref_tempo:.1f} BPM). This may make it feel more laid-back or heavy."
                )

    # -----------------------------------
    # Acousticness comparison
    # -----------------------------------
    user_acoustic = user.get("Acousticness (Proxy)")
    ref_acoustic = ref.get("ref_acousticness")

    if user_acoustic is not None and ref_acoustic is not None and not np.isnan(ref_acoustic):
        user_acoustic = float(user_acoustic)
        ref_acoustic = float(ref_acoustic)
        diff_ac = user_acoustic - ref_acoustic

        if diff_ac > 0.2:
            suggestions.append(
                "Your mix comes across more acoustic/organic than the reference. "
                "If you’re aiming for a more modern/processed sound, consider adding subtle "
                "saturation, layering synthetic elements, or tightening the low-end."
            )
        elif diff_ac < -0.2:
            suggestions.append(
                "Your mix is more synthetic/electronic than the reference. "
                "If you want a more organic feel, you could introduce more room ambience, "
                "natural instrument layers, or reduce overly-clean high end."
            )

    # -----------------------------------
    # Time signature comparison
    # -----------------------------------
    user_time_sig = user.get("Time Signature (Assumed)")
    ref_time_sig = ref.get("ref_time_signature")

    if user_time_sig is not None and ref_time_sig is not None and not np.isnan(ref_time_sig):
        # user_time_sig is an int like 4, ref_time_sig is usually 3, 4, etc.
        if int(round(ref_time_sig)) != int(round(user_time_sig)):
            suggestions.append(
                f"Your track feels like it’s in {int(user_time_sig)}/4, "
                f"whereas the reference is in {int(round(ref_time_sig))}/4. "
                "This can strongly affect groove and how the rhythm is perceived."
            )

    # -----------------------------------
    # Valence (mood) – informational only for now
    # -----------------------------------
    ref_valence = ref.get("ref_valence")
    if ref_valence is not None and not np.isnan(ref_valence):
        if ref_valence < 0.3:
            suggestions.append(
                "The reference track leans toward a darker/low-valence mood. "
                "You might compare whether your harmonic choices (minor vs major, "
                "dissonance, sound selection) support the mood you’re going for."
            )
        elif ref_valence > 0.7:
            suggestions.append(
                "The reference track has a bright/high-valence mood. "
                "Think about whether your chords, melodies, and sound palette match "
                "the emotional tone you’re targeting."
            )

    # -----------------------------------
    # Fallback if nothing specific triggered
    # -----------------------------------
    if not suggestions:
        suggestions.append(
            "Your mix is broadly in line with the reference on loudness, tempo, and overall profile. "
            "You can now focus on finer details like stereo imaging, EQ carving between instruments, "
            "and creative effects."
        )

    return suggestions


# -----------------------------------
# HELPERS
# -----------------------------------

def safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None

def fmt(val, pattern="{:.4f}"):
    v = safe_float(val)
    return pattern.format(v) if v is not None else "N/A"


# -----------------------------------
# MAIN ANALYSIS ENTRYPOINT
# -----------------------------------

def run_analysis(input_file, spotify_csv, genre="hip-hop"):
    """
    High-level function to:
      1. Convert/prepare the audio file
      2. Analyze the user's mix
      3. Load the Spotify dataset
      4. Find the closest reference track within a genre
      5. Compare mix vs reference and print suggestions
    """

    # 1) Convert audio (if it's already WAV, this just returns the same path)
    wav_file = convert_to_wav(input_file)

    if not wav_file:
        print("Could not process audio file. Exiting.")
        return

    # 2) Analyze user mix
    user_results = analyze_audio(wav_file)

    print("\n======================================")
    print("          USER MIX ANALYSIS           ")
    print("======================================")
    print(f"File: {wav_file}")
    print("--------------------------------------")
    print(f"Loudness (RMS):           {fmt(user_results.get('Loudness (RMS)'), '{:.6f}')}")
    print(f"Tempo (BPM):              {fmt(user_results.get('Tempo (BPM)'), '{:.2f}')}")
    print(f"Energy (RMS-based):       {fmt(user_results.get('Energy (RMS-based)'), '{:.6f}')}")
    print(f"Acousticness (Proxy):     {fmt(user_results.get('Acousticness (Proxy)'), '{:.3f}')}")
    print(f"Valence (Proxy):          {fmt(user_results.get('Valence (Proxy)'), '{:.3f}')}")
    print(f"Time Signature (Assumed): {user_results.get('Time Signature (Assumed)', 'N/A')}")
    print("--------------------------------------")
    if user_results.get("Suggestions"):
        print("Quick mix notes based on raw analysis:")
        for s in user_results["Suggestions"]:
            print(" -", s)
    else:
        print("No immediate issues detected from basic analysis.")

    # 3) Load dataset
    df = load_spotify_dataset(spotify_csv)

    if df is None:
        print("\nCould not load Spotify dataset. Exiting.")
        return

    print("\n======================================")
    print("         DATASET INFORMATION          ")
    print("======================================")
    print(f"Tracks loaded: {len(df)}")
    if "track_genre" in df.columns:
        unique_genres = df["track_genre"].astype(str).str.lower().unique()
        print(f"Example genres: {', '.join(list(unique_genres[:5]))} ...")
    else:
        print("No 'track_genre' column found; using all tracks.")

    print(f"\nTarget genre for comparison: {genre}")

    # 4) Find closest reference track (multi-feature normalized)
    ref = find_best_reference_match(df, user_results, genre=genre)

    print("\n======================================")
    print("        REFERENCE TRACK SUMMARY       ")
    print("======================================")
    print(f"Ref Loudness (dB):        {fmt(ref.get('ref_loudness'), '{:.2f}')}")
    print(f"Ref Tempo (BPM):          {fmt(ref.get('ref_tempo'), '{:.2f}')}")
    print(f"Ref Energy:               {fmt(ref.get('ref_energy'), '{:.3f}')}")
    print(f"Ref Valence:              {fmt(ref.get('ref_valence'), '{:.3f}')}")
    print(f"Ref Acousticness:         {fmt(ref.get('ref_acousticness'), '{:.3f}')}")
    print(f"Ref Time Signature:       {ref.get('ref_time_signature', 'N/A')}")

    # 5) Compare user mix to reference
    ref_suggestions = compare_to_reference(user_results, ref)

    print("\n======================================")
    print("   MIX vs. REFERENCE: SUGGESTIONS     ")
    print("======================================")
    for s in ref_suggestions:
        print(" -", s)

    print("\nDone.\n")

# -----------------------------------
# RUN EVERYTHING
# -----------------------------------

# 1. audio file
input_file = "C:/Users/sjrin/Downloads/auralis_prototype/auralis_prototype/saved_songs/Mac_Dre_2.wav"

# 2. Spotify dataset
spotify_csv = "C:/Users/sjrin/Downloads/auralis_prototype/auralis_prototype/spotify_dataset.csv/Challenge_2_dataset.csv"  # <-- Replace with actual path

run_analysis(input_file, spotify_csv, genre="r-n-b")
