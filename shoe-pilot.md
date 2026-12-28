# Same-color shoe pilot

Run python webcam_paired.py --shoes. Keep PNGs and raw logs local in sessions/shoes. A is the mug. B is the wearer's left shoe. C is the unfamiliar right shoe. Check framing before saving the empty floor. Keep shoes sole down, midfoot centered and toe along the arrow. Use consistent lacing. See REPLAY-PLAN.md for the fixed 20-frame design and shared original and guard replay. Capture once regardless of detection. Angles are approximate.

Two agents reviewed the protocol before testing. Expect little brightness advantage with same-color shoes. Shoe detection may fail and one missed enrollment can invalidate an entire gallery. Check prompts and metadata without a camera first. Report unknown coverage separately. A mirrored pair tests rejection of one counterpart, not general instance recognition.

## Additional detector-free diagnostic

After observing preview misses, two agents reviewed a separate full-frame control before running it. Use every recorded pose with a fixed all-ones mask over the full 192 by 144 image, both 64-byte layouts, the same two identities, fixed threshold and no retries or selective crops. Leave the primary outputs untouched. Expect greater coverage and weak rejection because the floor and exposure may dominate. This does not establish isolated shoe recognition.
