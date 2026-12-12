// Audio players serve local, attributed WAV files. No audio processing is run here.
document.querySelectorAll("audio").forEach((player) => player.setAttribute("preload", "none"));
