# Same-color shoe pilot

Run python webcam_paired.py --shoes. Keep PNGs and raw logs local in sessions/shoes. A is the mug. B is the wearer's left shoe. C is the unfamiliar right shoe. Check framing before saving the empty floor. Keep shoes sole down, midfoot centered and toe along the arrow. Use consistent lacing. See REPLAY-PLAN.md for the fixed 20-frame design and shared original and guard replay. Capture once regardless of detection. Angles are approximate.

Two agents reviewed the protocol before testing. Expect little brightness advantage with same-color shoes. Shoe detection may fail and one missed enrollment can invalidate an entire gallery. Check prompts and metadata without a camera first. Report unknown coverage separately. A mirrored pair tests rejection of one counterpart, not general instance recognition.

## Additional detector-free diagnostic

After observing preview misses, two agents reviewed a separate full-frame control before running it. Use every recorded pose with a fixed all-ones mask over the full 192 by 144 image, both 64-byte layouts, the same two identities, fixed threshold and no retries or selective crops. Leave the primary outputs untouched. Expect greater coverage and weak rejection because the floor and exposure may dominate. This does not establish isolated shoe recognition.

## Results on one pair

All 20 PNGs were saved and verified locally. The primary comparison produced no identity decisions. YOLO missed the first left-shoe enrollment view, so both box and mask galleries lacked the required four views. Background subtraction failed at enrollment too. None of the three right-shoe trials was a successful rejection or a false acceptance in that comparison.

For the separate diagnostic, run python PATH/full_frame.py SESSION_FOLDER from the live assets directory. It writes full-frame.csv locally without changing primary scores. Each algorithm used 64 bytes per enrolled appearance. Both recognized the mug 3/3 and the left shoe 3/3. Both falsely accepted the right shoe as the left 3/3. The score ranges for the two shoes overlapped across lighting conditions, so a single tighter cutoff cannot separate them perfectly on these trials.

One pair, approximate manual angles and a shared floor limit the conclusion. Brightness did not distinguish these shoes. Evaluate foreground isolation and left/right shape cues on additional pairs before claiming generalization. No images or raw logs are included.
