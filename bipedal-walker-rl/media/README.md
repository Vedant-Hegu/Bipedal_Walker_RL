# Media

Drop your actual files here before pushing to GitHub:

- `walker_final.mp4` (or `.gif`) - your best model's clean demo video
- `full_progress_montage.mp4` - the complete training-progress timelapse
- `phase1_training_plot.png` - the reward-per-episode plot from Phase 1
- `phase3_training_plot.png` - the reward-per-round plot from Phase 3 (the instability chart)

Tip: GitHub READMEs render GIFs inline but not MP4s directly. Convert your best clip to a GIF
(e.g. with `moviepy`: `VideoFileClip("walker_final.mp4").write_gif("walker_final.gif")`) if you
want it to autoplay right in the README.
