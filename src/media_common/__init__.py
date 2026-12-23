"""Code shared by the audio, video and multimodal stages; nothing here reads audio.

The audio modules import these names under their earlier names, so existing
imports such as ``src.audio.audio_baseline.AudioBaselineClassifier`` and saved
models keep working.
"""
